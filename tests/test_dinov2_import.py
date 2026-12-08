def test_dinov2_module_imports_without_torch():
    import app.ml.dinov2 as module

    assert module.INPUT_SIZE == 224
    assert callable(module.load_dinov2)