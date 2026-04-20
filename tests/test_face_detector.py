"""Tests for face detection. Requires InsightFace + buffalo_l model."""
import pytest
import numpy as np


def _has_insightface():
    try:
        import insightface
        return True
    except ImportError:
        return False


def _has_model(models_dir):
    from pathlib import Path
    return (Path(models_dir) / "insightface" / "models" / "buffalo_l").exists()


@pytest.mark.skipif(not _has_insightface(), reason="insightface not installed")
class TestFaceDetector:

    def test_detector_loads(self, models_dir):
        from src.face.detector import FaceDetector
        detector = FaceDetector(models_dir=models_dir, gpu_id=0)
        # Lazy load - should not raise
        _ = detector.app

    def test_detect_synthetic_no_crash(self, models_dir):
        """Smoke test: random image should return empty list without crashing."""
        from src.face.detector import FaceDetector
        detector = FaceDetector(models_dir=models_dir, gpu_id=0)

        # Random noise image (no real face)
        random_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        faces = detector.detect(random_img)
        assert isinstance(faces, list)
        # May or may not detect faces in random noise

    def test_detect_single_returns_none_on_blank(self, models_dir):
        from src.face.detector import FaceDetector
        detector = FaceDetector(models_dir=models_dir, gpu_id=0)

        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        result = detector.detect_single(blank)
        assert result is None


class TestFaceAligner:

    def test_aligner_init(self):
        from src.face.aligner import FaceAligner
        aligner = FaceAligner(face_size=128)
        assert aligner.face_size == 128
        assert aligner.template.shape == (5, 2)

    def test_aligner_512(self):
        from src.face.aligner import FaceAligner, ARCFACE_TEMPLATE_128
        aligner = FaceAligner(face_size=512)
        expected = ARCFACE_TEMPLATE_128 * (512 / 128)
        np.testing.assert_allclose(aligner.template, expected)


class TestFaceSelector:

    def _make_mock_face(self, bbox, score=0.9, embedding=None):
        """Create a mock face object."""
        class MockFace:
            pass
        f = MockFace()
        f.bbox = np.array(bbox, dtype=np.float32)
        f.det_score = score
        f.kps = np.zeros((5, 2), dtype=np.float32)
        f.embedding = embedding if embedding is not None else np.random.randn(512).astype(np.float32)
        return f

    def test_select_largest(self):
        from src.face.selector import FaceSelector
        from src.core.config import FaceSelectorConfig

        cfg = FaceSelectorConfig(strategy="largest")
        selector = FaceSelector(cfg)

        small_face = self._make_mock_face([10, 10, 50, 50])  # area = 40*40 = 1600
        large_face = self._make_mock_face([0, 0, 200, 200])  # area = 200*200 = 40000

        result = selector.select([small_face, large_face])
        assert result is large_face

    def test_select_highest_confidence(self):
        from src.face.selector import FaceSelector
        from src.core.config import FaceSelectorConfig

        cfg = FaceSelectorConfig(strategy="highest_confidence")
        selector = FaceSelector(cfg)

        low_conf = self._make_mock_face([10, 10, 100, 100], score=0.6)
        high_conf = self._make_mock_face([10, 10, 100, 100], score=0.95)

        result = selector.select([low_conf, high_conf])
        assert result is high_conf

    def test_select_empty_returns_none(self):
        from src.face.selector import FaceSelector
        from src.core.config import FaceSelectorConfig

        selector = FaceSelector(FaceSelectorConfig())
        result = selector.select([])
        assert result is None

    def test_tracking_resets(self):
        from src.face.selector import FaceSelector
        from src.core.config import FaceSelectorConfig

        selector = FaceSelector(FaceSelectorConfig())
        selector._prev_embedding = np.random.randn(512)
        selector.reset_tracking()
        assert selector._prev_embedding is None
