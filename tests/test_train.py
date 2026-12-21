def test_accuracy(tmp_path):
    from iris_classifier.train import train

    acc = train(
        test_size=0.2,
        random_state=42,
        output_dir=tmp_path,
    )

    assert acc >= 0.9
    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "confusion_matrix.png").exists()
