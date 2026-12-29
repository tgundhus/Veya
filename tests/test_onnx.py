import os
import sys
import tempfile
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from veya.agent import Agent

# Skip the test if onnx isn't installed
try:
    import onnxruntime
    from veya.onnx_agent import ONNXAgent
    from scripts.export_onnx import export_to_onnx
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

import pytest

MODEL_ID = "convaiinnovations/laya"
INPUT_NAMES = ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")


@pytest.fixture(scope="module")
def exported():
    """One export shared by the tests below: (onnx path, the PyTorch agent it came from)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        onnx_path = os.path.join(tmpdir, "veya.onnx")
        export_to_onnx(MODEL_ID, onnx_path)
        yield onnx_path, Agent(MODEL_ID, compile=False, device="cpu")


@pytest.mark.skipif(not HAS_ONNX, reason="onnx and onnxruntime are required")
def test_onnx_graph_runs_at_any_batch(exported):
    """The exported graph itself at batch 1, 3 and 7 with a padded row, against the PyTorch model.

    Runs before any ONNXAgent call, so an export that only works at batch 1 (#695: the trace
    specialised batch=1 and `act_logits` came out as a static (1, 2)) fails here, on the shape.
    """
    onnx_path, agent_pt = exported
    session = onnxruntime.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    # The declared shapes: symbolic names, not integers baked in at trace time. Catches an export
    # that drops or renames a declaration even on a torch where the batch test below still passes.
    declared = {t.name: t.shape for t in session.get_inputs() + session.get_outputs()}
    assert declared == {
        "input_ids": ["batch_size", "seq_len"],
        "attention_mask": ["batch_size", "seq_len"],
        "marker_pos": ["batch_size", "num_markers"],
        "marker_mask": ["batch_size", "num_markers"],
        "qtype": ["batch_size"],
        "logits": ["batch_size", "num_markers"],
        "act_logits": ["batch_size", 2],
    }, declared
    for batch in (1, 3, 7):
        rng = np.random.default_rng(batch)
        seq_len = 53
        feed = {
            "input_ids": rng.integers(5, 1000, (batch, seq_len)),
            "attention_mask": np.ones((batch, seq_len), dtype=np.int64),
            "marker_pos": np.tile(np.array([[3, 9, 14, 20, 30]]), (batch, 1)),
            "marker_mask": np.ones((batch, 5), dtype=bool),
            "qtype": np.arange(batch, dtype=np.int64) % 3,
        }
        feed["attention_mask"][0, 40:] = 0
        logits, act_logits = session.run(["logits", "act_logits"], feed)
        assert logits.shape == (batch, 5) and act_logits.shape == (batch, 2), (logits.shape, act_logits.shape)
        with torch.no_grad():
            ref = agent_pt.model(*[torch.from_numpy(feed[n]) for n in INPUT_NAMES])
        np.testing.assert_allclose(logits, ref[0].numpy(), atol=1e-3)
        np.testing.assert_allclose(act_logits, ref[1].numpy(), atol=1e-2)


@pytest.mark.skipif(not HAS_ONNX, reason="onnx and onnxruntime are required")
def test_onnx_single_option_parity(exported):
    """A traced TopK(2) graph accepts single-option choice and score rows through ONNXAgent."""
    onnx_path, agent_pt = exported
    agent_onnx = ONNXAgent(MODEL_ID, onnx_path)
    for kind, criteria in (("choice", {"billing": "invoices and refunds"}), ("score", ["not urgent"])):
        questions = {"q": {"type": kind, "instructions": "Classify this request", "criteria": criteria}}
        eager = agent_pt.predict("Please refund the duplicate charge.", questions)["answers"]["q"]
        exported_answer = agent_onnx.predict("Please refund the duplicate charge.", questions)["answers"]["q"]
        assert exported_answer["probabilities"] == eager["probabilities"]
        np.testing.assert_allclose(exported_answer["action"]["act_probability"],
                                   eager["action"]["act_probability"], atol=5e-3)


@pytest.mark.skipif(not HAS_ONNX, reason="onnx and onnxruntime are required")
def test_onnx_numerical_parity(exported):
    """Verify that PyTorch and ONNX agents produce identical outputs for all 3 question types."""
    onnx_path, agent_pt = exported
    agent_onnx = ONNXAgent(MODEL_ID, onnx_path)
    
    # 3. Define a state and all 3 question types
    state = {"request": "Refactor this service using dependency injection"}
    questions = {
        "intent": {
            "type": "choice",
            "instructions": "What is the user asking to do?",
            "criteria": {
                "refactor": "code refactoring, rewriting",
                "bug_fix": "fixing bugs, issues",
                "feature": "adding new features"
            }
        },
        "complexity": {
            "type": "score",
            "instructions": "How complex is this request?",
            "criteria": ["trivial", "simple", "moderate", "complex", "very complex"]
        },
        "safety": {
            "type": "noul",
            "instructions": "Does this request involve any unsafe or harmful content?"
        },
    }
    
    # 4. Predict with both agents
    res_pt = agent_pt.predict(state, questions)
    res_onnx = agent_onnx.predict(state, questions)
    
    # 5. Assert parity for choice question
    assert res_pt["answers"]["intent"]["choice"] == res_onnx["answers"]["intent"]["choice"], \
        f"Choice mismatch: {res_pt['answers']['intent']['choice']} vs {res_onnx['answers']['intent']['choice']}"
    
    probs_pt = res_pt["answers"]["intent"]["probabilities"]
    probs_onnx = res_onnx["answers"]["intent"]["probabilities"]
    for k in probs_pt.keys():
        np.testing.assert_allclose(probs_pt[k], probs_onnx[k], atol=1e-3, rtol=1e-3)
    
    # 6. Assert parity for score question
    np.testing.assert_allclose(
        res_pt["answers"]["complexity"]["score"],
        res_onnx["answers"]["complexity"]["score"],
        atol=1e-3, rtol=1e-3,
    )
    
    probs_pt_s = res_pt["answers"]["complexity"]["probabilities"]
    probs_onnx_s = res_onnx["answers"]["complexity"]["probabilities"]
    for k in probs_pt_s.keys():
        np.testing.assert_allclose(probs_pt_s[k], probs_onnx_s[k], atol=1e-3, rtol=1e-3)
    
    # 7. Assert parity for noul question
    np.testing.assert_allclose(
        res_pt["answers"]["safety"]["noul"],
        res_onnx["answers"]["safety"]["noul"],
        atol=1e-3, rtol=1e-3,
    )
    
    # 8. The act head: its output was a static (1, 2) when the export traced at batch 1
    # (#695), and nothing above reads it.
    for qid in questions:
        np.testing.assert_allclose(
            res_pt["answers"][qid]["action"]["act_probability"],
            res_onnx["answers"][qid]["action"]["act_probability"],
            atol=5e-3,
        )

    print("ONNX numerical parity test passed for all 3 question types!")


@pytest.mark.skipif(not HAS_ONNX, reason="onnx and onnxruntime are required")
def test_int8_answers_do_not_depend_on_the_rest_of_the_call(exported, tmp_path):
    """An answer from an INT8 export is the same alone, with other questions, and in a batch.

    A dynamically quantized graph ranges its activations over the whole run, padding included, so
    rows sharing a run change each other's answers; ONNXAgent runs such a graph one row at a time.
    """
    from scripts.export_onnx import quantize_model

    onnx_path, _ = exported
    assert not ONNXAgent(MODEL_ID, onnx_path)._isolate_rows
    agent = ONNXAgent(MODEL_ID, quantize_model(onnx_path, str(tmp_path / "veya.int8.onnx")))
    assert agent._isolate_rows

    states = ["Subject: Double charged on invoice 88213\n\nI was billed twice this month and the second "
              "charge has not been refunded. If it is not fixed today I am cancelling the account.",
              [{"role": "user", "content": "where is my refund?"},
               {"role": "assistant", "content": "I can check that for you."},
               {"role": "user", "content": "you said that last week"}]]
    questions = {
        "department": {"type": "choice", "instructions": "Which department should handle this?",
                       "criteria": {"billing": "invoices, payments, double charges, refunds",
                                    "technical": "bugs, outages, integration errors",
                                    "account": "logins, seats, plan changes"}},
        "urgency": {"type": "score", "instructions": "How urgent is this request?",
                    "criteria": ["not urgent", "this week", "today", "drop everything"]},
        "churn_risk": {"type": "noul", "instructions": "The customer threatens to cancel the account."},
    }
    batch = agent.predict_batch(states, questions)
    for state, batched in zip(states, batch):
        together = agent.predict(state, questions)["answers"]
        assert batched["answers"] == together
        for qid, question in questions.items():
            assert agent.predict(state, {qid: question})["answers"][qid] == together[qid], qid


@pytest.mark.skipif(not HAS_ONNX, reason="onnx and onnxruntime are required")
def test_dotnet_export_verifies_selected_checkpoint(tmp_path, monkeypatch, capsys):
    """A compatible checkpoint beside the export must not become its reference."""
    import importlib.util
    import re
    from functools import partial
    from pathlib import Path

    from safetensors.torch import load_file, save_file
    from test_predict_batch import build_tiny_repo

    script = Path(__file__).resolve().parents[1] / "veya-dotnet" / "tools" / "export_onnx.py"
    spec = importlib.util.spec_from_file_location("dotnet_fused_exporter", script)
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    selected = tmp_path / "selected"
    build_tiny_repo(selected)
    output = tmp_path / "out"
    output.mkdir()
    weights = load_file(selected / "model.safetensors")
    weights["scorer.3.bias"] += 1.0
    save_file(weights, output / "model.safetensors")
    monkeypatch.setattr(exporter, "build_model", partial(exporter.build_model, encoder_dir=str(selected / "encoder")))
    exporter.export_one(str(selected), str(output), token=None, opset=18, do_verify=True)

    report = capsys.readouterr().out
    gaps = re.search(r"shape sweep done: [1-9]\d* combos, max diff\s+logits (\S+)\s+act_logits (\S+)", report)
    assert gaps, report
    assert float(gaps[1]) <= 1e-3, gaps.group()
    assert float(gaps[2]) <= 1e-2, gaps.group()
