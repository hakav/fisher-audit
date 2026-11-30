"""Eager, single-position suffixes for supported Hugging Face decoders."""

from dataclasses import dataclass, replace
import inspect
from typing import Optional

import numpy as np
import torch
from torch.nn import functional as F
from transformers import DynamicCache


_FAMILIES = {"qwen2", "llama", "mistral", "gemma2", "gemma3", "gemma3_text"}
_GEMMA = {"gemma2", "gemma3", "gemma3_text"}


@dataclass(frozen=True)
class PromptState:
    """Frozen prefix snapshots and a native clean reference for one prompt."""

    prompt_ids: tuple[int, ...]
    h_cut: torch.Tensor
    prefix_kv: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    position_ids: torch.Tensor
    cache_position: torch.Tensor
    rotary: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    attention_masks: tuple[Optional[torch.Tensor], ...]
    clean_final_hidden: torch.Tensor
    clean_logits: torch.Tensor
    native_logits: torch.Tensor
    clean_probs: np.ndarray
    cut_layer: int
    clean_probs_fp32: Optional[torch.Tensor] = None


def _backbone(model):
    candidates = [model]
    for _ in range(3):
        for candidate in candidates:
            if all(hasattr(candidate, name) for name in ("layers", "norm", "rotary_emb")):
                return candidate
        candidates = [
            child for candidate in candidates
            for name in ("model", "language_model", "text_model")
            if (child := getattr(candidate, name, None)) is not None
        ]
    raise TypeError("Could not resolve a supported text decoder with layers, norm, and rotary_emb.")


def _require_eager(model, decoder, layers):
    for config in (model.config, decoder.config):
        config._attn_implementation = "eager"
    for layer in layers:
        attention = layer.self_attn
        config = attention.config
        config._attn_implementation = "eager"
        # Older Transformers variants select a class with a fixed fused path.
        name = type(attention).__name__.casefold()
        if "flash" in name or "sdpa" in name or "flex" in name:
            raise TypeError("Load this checkpoint with attn_implementation='eager' before making the adapter.")


def _prepare_layer_specs(layers):
    specs = []
    for layer in layers:
        attention = layer.self_attn
        signature = inspect.signature(attention.forward)
        params = signature.parameters
        cache_name = next((name for name in ("past_key_values", "past_key_value") if name in params), None)
        if cache_name is None or "position_embeddings" not in params:
            raise TypeError(f"Unsupported eager attention signature on {type(attention).__name__}.")
        specs.append((signature, cache_name))
    return specs


def _clone_rotary(position_embeddings):
    if (not isinstance(position_embeddings, (tuple, list)) or len(position_embeddings) != 2
            or any(not torch.is_tensor(value) or value.ndim < 2 for value in position_embeddings)):
        raise TypeError("Expected the native attention's cosine/sine rotary pair.")
    return tuple(value[..., -1:, :].detach().clone() for value in position_embeddings)


def _cpu_double(value):
    if torch.is_tensor(value):
        return value.detach().cpu().double()
    return torch.as_tensor(np.array(value, dtype=np.float64, copy=True))


def _linear_double(value, layer):
    bias = None if layer.bias is None else _cpu_double(layer.bias)
    return F.linear(value, _cpu_double(layer.weight), bias)


def _rms_double(value, layer):
    scale = torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + layer.variance_epsilon)
    return (value * scale) * _cpu_double(layer.weight)


def _rotate_double(value, cosine, sine):
    left, right = value.chunk(2, dim=-1)
    return value * cosine + torch.cat((-right, left), dim=-1) * sine


class HFSuffixAdapter:
    """Expose the suffix after a chosen block input in a float32 causal LM.

    Prefill uses native eager attention. The attention hooks snapshot each
    return from the prefill cache's update and its actual last-query mask.
    A suffix call then clones the prefix into a fresh DynamicCache and asks
    the eager attention modules to append only the supplied position.
    """

    def __init__(self, model, tokenizer, cut_layer, device=None, dtype=torch.float32):
        if dtype != torch.float32:
            raise ValueError("The exact suffix adapter requires torch.float32.")
        self.model, self.tokenizer = model, tokenizer
        self.decoder = _backbone(model)
        family = getattr(self.decoder.config, "model_type", getattr(model.config, "model_type", None))
        if family not in _FAMILIES:
            raise TypeError(f"Unsupported text model type {family!r}; expected one of {sorted(_FAMILIES)}.")
        self.family = family
        self.layers = self.decoder.layers
        self.num_layers = len(self.layers)
        if not isinstance(cut_layer, int) or not 0 <= cut_layer < self.num_layers:
            raise ValueError(f"cut_layer must be an integer in [0, {self.num_layers - 1}].")
        self.cut_layer = cut_layer
        self.final_norm = self.decoder.norm
        self.rotary_emb = self.decoder.rotary_emb
        self.rotary_emb_local = getattr(self.decoder, "rotary_emb_local", None)
        self.lm_head = model.get_output_embeddings()
        if not isinstance(self.lm_head, torch.nn.Linear):
            raise TypeError("Expected a linear native lm_head; quantized heads are unsupported.")
        output_device = self.lm_head.weight.device
        self.device = torch.device(device) if device is not None else output_device
        self.dtype = dtype
        self.model.to(device=self.device, dtype=dtype).eval().requires_grad_(False)
        self.vocab_size, self.hidden_size = self.lm_head.weight.shape
        self.width = self.hidden_size
        c = getattr(self.decoder.config, "final_logit_softcapping", None)
        if c is None:
            c = getattr(model.config, "final_logit_softcapping", None)
        self.final_logit_softcapping = float(c) if c is not None and c > 0 else None
        _require_eager(model, self.decoder, self.layers)
        self._specs = _prepare_layer_specs(self.layers[self.cut_layer:])
        self._model_parameters = inspect.signature(self.model.forward).parameters
        if any(not all(hasattr(layer, key) for key in ("pre_feedforward_layernorm", "post_feedforward_layernorm"))
               for layer in self.layers[self.cut_layer:]) and family in _GEMMA:
            raise TypeError("Expected the Gemma decoder's pre- and post-feedforward normalizers.")

    def _tensor(self, value):
        if torch.is_tensor(value):
            return value.to(device=self.device, dtype=self.dtype)
        return torch.as_tensor(np.array(value, dtype=np.float32, order="C", copy=True), device=self.device)

    def _residual(self, value):
        x = self._tensor(value)
        if x.shape != (self.hidden_size,):
            raise ValueError(f"Expected a single residual vector of shape ({self.hidden_size},).")
        return x

    def head_logits(self, final_hidden):
        logits = self.lm_head(self._tensor(final_hidden))
        cap = self.final_logit_softcapping
        return logits if cap is None else torch.tanh(logits / cap) * cap

    def _head_derivative_scale(self, final_hidden):
        cap = self.final_logit_softcapping
        if cap is None:
            return 1.0
        raw = self.lm_head(self._tensor(final_hidden))
        return 1.0 - torch.tanh(raw / cap).square()

    def head_jvp(self, final_hidden, tangent):
        """Apply the exact native logit-head JVP to a final-residual tangent."""
        return F.linear(self._tensor(tangent), self.lm_head.weight) * self._head_derivative_scale(final_hidden)

    def head_vjp(self, final_hidden, cotangent):
        """Pull a logit cotangent back through the native bias/soft cap."""
        scaled = self._tensor(cotangent) * self._head_derivative_scale(final_hidden)
        # Match the verified batched product. The rank-one linear kernel
        # with transposed weights gives incorrect results on some MPS builds.
        pullback = scaled.reshape(-1, self.vocab_size) @ self.lm_head.weight
        return pullback.reshape(*scaled.shape[:-1], self.hidden_size)

    def _prompt_tokens(self, prompt_ids):
        if isinstance(prompt_ids, str):
            if self.tokenizer is None:
                raise ValueError("A tokenizer is required for raw text prompts.")
            prompt_ids = self.tokenizer.encode(prompt_ids, add_special_tokens=False)
        ids = torch.as_tensor(prompt_ids, dtype=torch.long, device=self.device)
        if ids.ndim == 1:
            ids = ids[None]
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[-1] == 0:
            raise ValueError("prepare_prompt expects one nonempty, unpadded sequence of token IDs.")
        return ids

    @torch.no_grad()
    def prepare_prompt(self, prompt_ids):
        """Snapshot the native causal prefix and block input for a single prompt."""
        ids = self._prompt_tokens(prompt_ids)
        n_tokens = ids.shape[-1]
        cut_position = torch.tensor([n_tokens - 1], device=self.device, dtype=torch.long)
        kv, masks, rotary, state = {}, {}, {}, {}
        originals = {}
        handles = []

        def observe_cut(_, args, kwargs):
            tensor = args[0] if args else kwargs["hidden_states"]
            state["h_cut"] = tensor[0, -1].detach().clone()

        def observe_final(_, _args, tensor):
            state["clean_final_hidden"] = tensor[0, -1].detach().clone()

        def capture_cache(cache):
            if cache is None or not callable(getattr(cache, "update", None)):
                raise TypeError("Native prefill must expose a DynamicCache-compatible update method.")
            identity = id(cache)
            if identity in originals:
                return
            update = cache.update
            saved_instance_update = vars(cache).get("update")
            had_update = "update" in vars(cache)

            def observe_update(*args, **kwargs):
                key = args[0] if args else kwargs["key_states"]
                index = int(args[2] if len(args) > 2 else kwargs["layer_idx"])
                result = update(*args, **kwargs)
                if index >= self.cut_layer:
                    key_used, value_used = result[:2]
                    length = key_used.shape[-2]
                    if (length < 1 or length > n_tokens
                            or not torch.equal(key_used[..., -1:, :], key[..., -1:, :])):
                        raise TypeError("Unsupported native cache order: the final prompt token was not last.")
                    kv[index] = (key_used[..., :-1, :].detach().clone(),
                                 value_used[..., :-1, :].detach().clone())
                return result

            cache.update = observe_update
            originals[identity] = cache, had_update, saved_instance_update

        def observe_attention(index, signature, cache_name):
            def hook(_module, args, kwargs):
                bound = signature.bind_partial(*args, **kwargs).arguments
                mask = bound.get("attention_mask")
                if mask is not None and mask.ndim != 4:
                    raise TypeError("The eager native attention mask must be four-dimensional.")
                masks[index] = None if mask is None else mask[..., -1:, :].detach().clone()
                rotary[index] = _clone_rotary(bound.get("position_embeddings"))
                capture_cache(bound.get(cache_name))
            return hook

        try:
            handles.append(self.layers[self.cut_layer].register_forward_pre_hook(observe_cut, with_kwargs=True))
            handles.append(self.final_norm.register_forward_hook(observe_final))
            for index, (signature, cache_name) in enumerate(self._specs, start=self.cut_layer):
                handles.append(self.layers[index].self_attn.register_forward_pre_hook(
                    observe_attention(index, signature, cache_name), with_kwargs=True,
                ))
            keep_name = next((name for name in ("logits_to_keep", "num_logits_to_keep")
                              if name in self._model_parameters), None)
            kwargs = {keep_name: 1} if keep_name is not None else {}
            native = self.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                use_cache=True, return_dict=True, **kwargs)
            native_logits = native.logits[0, -1].detach().clone()
        finally:
            for handle in reversed(handles):
                handle.remove()
            for cache, had_update, original in originals.values():
                if had_update:
                    cache.update = original
                else:
                    del cache.update

        indices = tuple(range(self.cut_layer, self.num_layers))
        if (set(kv) != set(indices) or set(masks) != set(indices) or set(rotary) != set(indices)
                or set(state) != {"h_cut", "clean_final_hidden"}):
            raise TypeError("Native prefill did not expose every expected suffix layer and readout.")
        if native_logits.shape != (self.vocab_size,) or native_logits.dtype != self.dtype:
            raise TypeError("Expected one native float32 full-vocabulary logit vector.")

        prompt = PromptState(
            tuple(map(int, ids[0].tolist())), state["h_cut"], tuple(kv[i] for i in indices),
            cut_position[None], cut_position, tuple(rotary[i] for i in indices),
            tuple(masks[i] for i in indices), state["clean_final_hidden"],
            native_logits, native_logits, np.empty(0, dtype=np.float64), self.cut_layer,
        )
        final = self.suffix_final_hidden(prompt, prompt.h_cut)
        clean_logits = self.head_logits(final)
        scores = clean_logits.detach().cpu().double().numpy()
        p = np.exp(scores - scores.max())
        p /= p.sum()
        p.setflags(write=False)
        p_device = torch.from_numpy(p.astype(np.float32)).to(self.device)
        return replace(prompt, clean_final_hidden=final, clean_logits=clean_logits,
                       clean_probs=p, clean_probs_fp32=p_device)

    def _fresh_cache(self, state):
        cache = DynamicCache()
        for index, (key, value) in enumerate(state.prefix_kv, start=self.cut_layer):
            cache.update(key.clone(), value.clone(), index)
        return cache

    def suffix_final_hidden(self, state, h):
        """Run layers from cut_layer through final norm at the last prompt token."""
        if state.cut_layer != self.cut_layer or len(state.prefix_kv) != len(self._specs):
            raise ValueError("The prompt prefix belongs to another cut-layer suffix.")
        h = self._residual(h)[None, None]
        cache = self._fresh_cache(state)
        for i, (signature, cache_name) in enumerate(self._specs):
            layer = self.layers[self.cut_layer + i]
            params = signature.parameters
            kwargs = {
                cache_name: cache, "position_embeddings": state.rotary[i],
                "attention_mask": state.attention_masks[i],
            }
            if "cache_position" in params:
                kwargs["cache_position"] = state.cache_position
            if "position_ids" in params:
                kwargs["position_ids"] = state.position_ids
            attention = layer.self_attn(layer.input_layernorm(h), **kwargs)
            if isinstance(attention, (tuple, list)):
                attention = attention[0]
            if self.family in _GEMMA:
                h = h + layer.post_attention_layernorm(attention)
                h = h + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(h)))
            else:
                h = h + attention
                h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.final_norm(h)[0, 0]

    def suffix_logits(self, state, h):
        return self.head_logits(self.suffix_final_hidden(state, h))

    @torch.no_grad()
    def suffix_logits_float64(self, state, edited_h):
        """Replay clean and edited logits in float64 on the captured prompt prefix.

        This numerical check reads the same model parameters and prefix
        snapshot as the eager float32 suffix. It evaluates both residuals
        together and converts one projection at a time to limit peak memory.
        """
        if self.family not in {"qwen2", "llama", "mistral"}:
            raise NotImplementedError(f"The float64 finite replay does not support {self.family!r}.")
        if state.cut_layer != self.cut_layer or len(state.prefix_kv) != len(self._specs):
            raise ValueError("The prompt prefix belongs to another cut-layer suffix.")
        edited_h = _cpu_double(edited_h)
        if edited_h.shape != (self.hidden_size,):
            raise ValueError(f"Expected a single residual vector of shape ({self.hidden_size},).")
        h = torch.stack((_cpu_double(state.h_cut), edited_h))[:, None, :]
        for offset, layer in enumerate(self.layers[self.cut_layer:]):
            attention = layer.self_attn
            x = _rms_double(h, layer.input_layernorm)
            shape = (h.shape[0], 1, -1, attention.head_dim)
            q = _linear_double(x, attention.q_proj).reshape(shape).transpose(1, 2)
            k = _linear_double(x, attention.k_proj).reshape(shape).transpose(1, 2)
            v = _linear_double(x, attention.v_proj).reshape(shape).transpose(1, 2)
            cosine, sine = (_cpu_double(value).unsqueeze(1) for value in state.rotary[offset])
            q, k = _rotate_double(q, cosine, sine), _rotate_double(k, cosine, sine)
            prefix_k, prefix_v = (_cpu_double(value) for value in state.prefix_kv[offset])
            k = torch.cat((prefix_k.expand(h.shape[0], -1, -1, -1), k), dim=-2)
            v = torch.cat((prefix_v.expand(h.shape[0], -1, -1, -1), v), dim=-2)
            groups = attention.num_key_value_groups
            keys = k.repeat_interleave(groups, dim=1)
            values = v.repeat_interleave(groups, dim=1)
            scores = (q @ keys.transpose(-2, -1)) * attention.scaling
            mask = state.attention_masks[offset]
            if mask is not None:
                scores = scores + _cpu_double(mask[..., :keys.shape[-2]])
            attended = (scores.softmax(dim=-1) @ values).transpose(1, 2).reshape(h.shape[0], 1, -1)
            h = h + _linear_double(attended, attention.o_proj)
            x = _rms_double(h, layer.post_attention_layernorm)
            gate = layer.mlp.act_fn(_linear_double(x, layer.mlp.gate_proj))
            up = _linear_double(x, layer.mlp.up_proj)
            h = h + _linear_double(gate * up, layer.mlp.down_proj)
        final = _rms_double(h[:, 0], self.final_norm)
        logits = torch.empty((h.shape[0], self.vocab_size), dtype=torch.float64, device="cpu")
        for start in range(0, self.vocab_size, 8192):
            stop = min(start + 8192, self.vocab_size)
            bias = self.lm_head.bias
            logits[:, start:stop] = F.linear(
                final, _cpu_double(self.lm_head.weight[start:stop]),
                None if bias is None else _cpu_double(bias[start:stop]),
            )
        cap = self.final_logit_softcapping
        return ((logits / cap).tanh() * cap if cap is not None else logits).unbind()

    def suffix_jvp_final(self, state, h, v, *, method="exact", return_primal=False):
        """Use exact forward AD unless a caller explicitly asks for a diagnostic FD."""
        h, v = self._residual(h).detach(), self._residual(v).detach()
        with torch.no_grad():
            if method == "exact":
                primal, tangent = torch.func.jvp(lambda x: self.suffix_final_hidden(state, x), (h,), (v,))
                return (primal, tangent) if return_primal else tangent
            if method != "fd":
                raise ValueError("JVP method must be 'exact' or explicit diagnostic 'fd'.")
            length = float(torch.linalg.vector_norm(v))
            if length == 0:
                return (self.suffix_final_hidden(state, h), v) if return_primal else v
            step = 1e-3 * max(float(torch.linalg.vector_norm(h)), 1e-12) / length
            tangent = (self.suffix_final_hidden(state, h + step * v)
                       - self.suffix_final_hidden(state, h - step * v)) / (2 * step)
            return (self.suffix_final_hidden(state, h), tangent) if return_primal else tangent

    @torch.enable_grad()
    def suffix_vjp_final(self, state, h, g_final):
        h = self._residual(h).detach().requires_grad_(True)
        g_final = self._residual(g_final).detach()
        out = self.suffix_final_hidden(state, h)
        gradient, = torch.autograd.grad(out, h, grad_outputs=g_final, create_graph=False)
        return gradient.detach()
