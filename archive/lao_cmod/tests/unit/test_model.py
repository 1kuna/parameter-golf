from __future__ import annotations

import copy
import io
import unittest
import zlib

import torch

from src.chunk_memory import CompletedChunkMemoryConfig
from src.chunk_memory_attention import CompletedChunkAttentionMemoryConfig
from src.chunk_modulation import CompletedChunkModulationConfig
from src.chunk_recurrent_memory import CompletedChunkRecurrentMemoryConfig, CompletedChunkRecurrentStateConfig
from src.lao import LAOConfig
from train_gpt import GPT, dequantize_state_dict_int8, quantize_state_dict_int8


def _grad_norm(params: list[torch.nn.Parameter]) -> float:
    total = 0.0
    for param in params:
        if param.grad is not None:
            total += float(param.grad.float().pow(2).sum().item())
    return total ** 0.5


class LAOModelTests(unittest.TestCase):
    def _build_models(self) -> tuple[GPT, GPT]:
        lao_config = LAOConfig(chunk_size=4, d_kq=4, d_lao=8, smoothing_steps=1, num_heads=4)
        vanilla = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
        )
        lao = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=lao_config,
        )
        shared = lao.state_dict()
        for name, tensor in vanilla.state_dict().items():
            if name in shared:
                shared[name] = tensor
        lao.load_state_dict(shared, strict=True)
        return vanilla, lao

    def test_forward_logits_are_finite(self) -> None:
        _, lao = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        logits = lao.forward_logits(x)
        self.assertEqual(tuple(logits.shape), (2, 8, 32))
        self.assertTrue(torch.isfinite(logits).all())

    def test_zero_init_model_matches_vanilla(self) -> None:
        vanilla, lao = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        self.assertTrue(torch.allclose(lao.forward_logits(x), vanilla.forward_logits(x), atol=1e-6, rtol=1e-5))

    def test_lao_gradient_warmup_respects_zero_init_attention_branch(self) -> None:
        _, lao = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        y = torch.randint(0, 32, (2, 8))

        loss = lao(x, y)
        loss.backward()
        groups = lao.lao.parameter_groups()
        step1 = {name: _grad_norm(params) for name, params in groups.items()}
        self.assertLess(step1["zero_init_projection"], 1e-10)
        self.assertLess(step1["query_projection"], 1e-10)
        self.assertLess(step1["pooling"], 1e-10)
        self.assertLess(step1["smoothing"], 1e-10)

        attn_proj_opt = torch.optim.SGD([block.attn.proj.weight for block in lao.blocks], lr=1.0)
        attn_proj_opt.step()
        attn_proj_opt.zero_grad(set_to_none=True)
        lao.zero_grad(set_to_none=True)

        loss = lao(x, y)
        loss.backward()
        step2 = {name: _grad_norm(params) for name, params in groups.items()}
        self.assertGreater(step2["zero_init_projection"], 1e-6)
        self.assertLess(step2["query_projection"], 1e-10)
        self.assertLess(step2["pooling"], 1e-10)
        self.assertLess(step2["smoothing"], 1e-10)

        opt = torch.optim.SGD(groups["zero_init_projection"], lr=1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        lao.zero_grad(set_to_none=True)

        loss = lao(x, y)
        loss.backward()
        step3 = {name: _grad_norm(params) for name, params in groups.items()}
        self.assertGreater(step3["zero_init_projection"], 1e-6)
        self.assertGreater(step3["query_projection"], 1e-12)
        self.assertGreater(step3["pooling"], 1e-12)
        self.assertLess(step3["smoothing"], 1e-10)

    def test_int8_roundtrip_preserves_logits(self) -> None:
        _, lao = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        expected = lao.forward_logits(x)

        quant_obj, _ = quantize_state_dict_int8(copy.deepcopy(lao.state_dict()))
        buf = io.BytesIO()
        torch.save(quant_obj, buf)
        blob = zlib.compress(buf.getvalue(), level=9)
        restored = torch.load(io.BytesIO(zlib.decompress(blob)), map_location="cpu")

        roundtripped = copy.deepcopy(lao)
        roundtripped.load_state_dict(dequantize_state_dict_int8(restored), strict=True)
        actual = roundtripped.forward_logits(x)

        self.assertLess(float((actual - expected).abs().max().item()), 0.05)


class CompletedChunkMemoryModelTests(unittest.TestCase):
    def _build_models(self, *, inject_stage: str = "post") -> tuple[GPT, GPT]:
        ccm_config = CompletedChunkMemoryConfig(chunk_size=4, d_mem=4, num_heads=4)
        vanilla = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=None,
            chunk_memory_inject_stage="post",
        )
        ccm = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=ccm_config,
            chunk_memory_inject_stage=inject_stage,
        )
        shared = ccm.state_dict()
        for name, tensor in vanilla.state_dict().items():
            if name in shared:
                shared[name] = tensor
        ccm.load_state_dict(shared, strict=True)
        return vanilla, ccm

    def test_zero_init_model_matches_vanilla(self) -> None:
        vanilla, ccm = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        self.assertTrue(torch.allclose(ccm.forward_logits(x), vanilla.forward_logits(x), atol=1e-6, rtol=1e-5))

    def test_forward_logits_are_finite(self) -> None:
        _, ccm = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        logits = ccm.forward_logits(x)
        self.assertEqual(tuple(logits.shape), (2, 8, 32))
        self.assertTrue(torch.isfinite(logits).all())

    def test_zero_init_pre_attention_model_matches_vanilla(self) -> None:
        vanilla, ccm = self._build_models(inject_stage="pre")
        x = torch.randint(0, 32, (2, 8))
        self.assertTrue(torch.allclose(ccm.forward_logits(x), vanilla.forward_logits(x), atol=1e-6, rtol=1e-5))

    def test_zero_init_slot_attention_memory_matches_vanilla(self) -> None:
        ccm_config = CompletedChunkMemoryConfig(chunk_size=4, d_mem=4, num_heads=4, num_slots=2, pooling_type="slot_attn")
        vanilla = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=None,
            chunk_memory_inject_stage="post",
        )
        ccm = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=ccm_config,
            chunk_memory_inject_stage="post",
        )
        shared = ccm.state_dict()
        for name, tensor in vanilla.state_dict().items():
            if name in shared:
                shared[name] = tensor
        ccm.load_state_dict(shared, strict=True)
        x = torch.randint(0, 32, (2, 8))
        self.assertTrue(torch.allclose(ccm.forward_logits(x), vanilla.forward_logits(x), atol=1e-6, rtol=1e-5))


class CompletedChunkAttentionMemoryModelTests(unittest.TestCase):
    def _build_models(self) -> tuple[GPT, GPT]:
        cam_config = CompletedChunkAttentionMemoryConfig(chunk_size=4, num_heads=4, head_dim=4)
        vanilla = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=None,
            chunk_memory_inject_stage="post",
            chunk_attention_memory_config=None,
        )
        cam = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=None,
            chunk_memory_inject_stage="post",
            chunk_attention_memory_config=cam_config,
        )
        shared = cam.state_dict()
        for name, tensor in vanilla.state_dict().items():
            if name in shared:
                shared[name] = tensor
        cam.load_state_dict(shared, strict=True)
        return vanilla, cam

    def test_zero_init_model_matches_vanilla(self) -> None:
        vanilla, cam = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        self.assertTrue(torch.allclose(cam.forward_logits(x), vanilla.forward_logits(x), atol=1e-6, rtol=1e-5))

    def test_forward_logits_are_finite(self) -> None:
        _, cam = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        logits = cam.forward_logits(x)
        self.assertEqual(tuple(logits.shape), (2, 8, 32))
        self.assertTrue(torch.isfinite(logits).all())


class CompletedChunkRecurrentMemoryModelTests(unittest.TestCase):
    def _build_models(self) -> tuple[GPT, GPT]:
        crm_config = CompletedChunkRecurrentMemoryConfig(chunk_size=4, d_mem=4, num_heads=4)
        vanilla = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=None,
            chunk_memory_inject_stage="post",
            chunk_attention_memory_config=None,
            chunk_recurrent_memory_config=None,
        )
        crm = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=None,
            chunk_memory_inject_stage="post",
            chunk_attention_memory_config=None,
            chunk_recurrent_memory_config=crm_config,
        )
        shared = crm.state_dict()
        for name, tensor in vanilla.state_dict().items():
            if name in shared:
                shared[name] = tensor
        crm.load_state_dict(shared, strict=True)
        return vanilla, crm

    def test_zero_init_model_matches_vanilla(self) -> None:
        vanilla, crm = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        self.assertTrue(torch.allclose(crm.forward_logits(x), vanilla.forward_logits(x), atol=1e-6, rtol=1e-5))

    def test_forward_logits_are_finite(self) -> None:
        _, crm = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        logits = crm.forward_logits(x)
        self.assertEqual(tuple(logits.shape), (2, 8, 32))
        self.assertTrue(torch.isfinite(logits).all())


class CompletedChunkRecurrentStateModelTests(unittest.TestCase):
    def _build_models(self) -> tuple[GPT, GPT]:
        crs_config = CompletedChunkRecurrentStateConfig(chunk_size=4)
        vanilla = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=None,
            chunk_memory_inject_stage="post",
            chunk_attention_memory_config=None,
            chunk_recurrent_memory_config=None,
            chunk_recurrent_state_config=None,
        )
        crs = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=None,
            chunk_memory_inject_stage="post",
            chunk_attention_memory_config=None,
            chunk_recurrent_memory_config=None,
            chunk_recurrent_state_config=crs_config,
        )
        shared = crs.state_dict()
        for name, tensor in vanilla.state_dict().items():
            if name in shared:
                shared[name] = tensor
        crs.load_state_dict(shared, strict=True)
        return vanilla, crs

    def test_zero_init_model_matches_vanilla(self) -> None:
        vanilla, crs = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        self.assertTrue(torch.allclose(crs.forward_logits(x), vanilla.forward_logits(x), atol=1e-6, rtol=1e-5))

    def test_forward_logits_are_finite(self) -> None:
        _, crs = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        logits = crs.forward_logits(x)
        self.assertEqual(tuple(logits.shape), (2, 8, 32))
        self.assertTrue(torch.isfinite(logits).all())


class CompletedChunkModulationModelTests(unittest.TestCase):
    def _build_models(self, *, stage: str = "all", recurrence_type: str = "gru") -> tuple[GPT, GPT]:
        cmod_config = CompletedChunkModulationConfig(chunk_size=4, recurrence_type=recurrence_type)
        vanilla = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=None,
            chunk_memory_inject_stage="post",
            chunk_attention_memory_config=None,
            chunk_recurrent_memory_config=None,
            chunk_recurrent_state_config=None,
            chunk_modulation_config=None,
            chunk_modulation_stage="all",
        )
        cmod = GPT(
            vocab_size=32,
            num_layers=4,
            model_dim=16,
            num_heads=4,
            num_kv_heads=2,
            mlp_mult=2,
            tie_embeddings=True,
            tied_embed_init_std=0.02,
            logit_softcap=30.0,
            rope_base=10_000.0,
            qk_gain_init=1.0,
            lao_config=None,
            chunk_memory_config=None,
            chunk_memory_inject_stage="post",
            chunk_attention_memory_config=None,
            chunk_recurrent_memory_config=None,
            chunk_recurrent_state_config=None,
            chunk_modulation_config=cmod_config,
            chunk_modulation_stage=stage,
        )
        shared = cmod.state_dict()
        for name, tensor in vanilla.state_dict().items():
            if name in shared:
                shared[name] = tensor
        cmod.load_state_dict(shared, strict=True)
        return vanilla, cmod

    def test_zero_init_model_matches_vanilla(self) -> None:
        vanilla, cmod = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        self.assertTrue(torch.allclose(cmod.forward_logits(x), vanilla.forward_logits(x), atol=1e-6, rtol=1e-5))

    def test_forward_logits_are_finite(self) -> None:
        _, cmod = self._build_models()
        x = torch.randint(0, 32, (2, 8))
        logits = cmod.forward_logits(x)
        self.assertEqual(tuple(logits.shape), (2, 8, 32))
        self.assertTrue(torch.isfinite(logits).all())

    def test_zero_init_decoder_only_model_matches_vanilla(self) -> None:
        vanilla, cmod = self._build_models(stage="decoder")
        x = torch.randint(0, 32, (2, 8))
        self.assertTrue(torch.allclose(cmod.forward_logits(x), vanilla.forward_logits(x), atol=1e-6, rtol=1e-5))

    def test_zero_init_input_only_model_matches_vanilla(self) -> None:
        vanilla, cmod = self._build_models(recurrence_type="input_only")
        x = torch.randint(0, 32, (2, 8))
        self.assertTrue(torch.allclose(cmod.forward_logits(x), vanilla.forward_logits(x), atol=1e-6, rtol=1e-5))


if __name__ == "__main__":
    unittest.main()
