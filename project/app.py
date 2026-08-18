import socket

# ── Monkey-patch gradio_client bug ──────────────────────────────
# The installed gradio_client has a bug where get_type() does
# `"const" in schema` but schema can be a bool (True/False),
# causing TypeError. This patches it before Gradio uses it.
import gradio_client.utils as _gc_utils

_original_get_type = _gc_utils.get_type


def _patched_get_type(schema):
    if not isinstance(schema, dict):
        return "any"
    return _original_get_type(schema)


_gc_utils.get_type = _patched_get_type

_original_json_schema = _gc_utils._json_schema_to_python_type


def _patched_json_schema(schema, defs=None):
    if not isinstance(schema, dict):
        return "any"
    return _original_json_schema(schema, defs)


_gc_utils._json_schema_to_python_type = _patched_json_schema
# ────────────────────────────────────────────────────────────────

import gradio as gr

from predict import predict


def get_free_port(start=7860, end=7900):
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("0.0.0.0", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free Gradio port found in range 7860-7900")


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(
        type="numpy",
        label="Upload Cat/Dog Image"
    ),
    outputs=gr.Label(num_top_classes=2, label="Prediction"),
    title="🐱 Cat vs 🐶 Dog Classifier",
    description="Upload an image to classify it as a cat or dog."
)


demo.launch(
    server_name="127.0.0.1",
    server_port=get_free_port(),
    share=True
)