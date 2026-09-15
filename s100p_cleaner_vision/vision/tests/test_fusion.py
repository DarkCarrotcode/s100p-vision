import unittest

from cleaner_vision.fusion import SurfaceContactEvidence, fuse_candidate_evidence
from cleaner_vision.protocol import (
    Detection,
    FrameDetections,
    ImageInfo,
    ModelInfo,
    Position,
    Timing,
)


def _event(role, detections, *, seq=2, capture=1_000_000_000):
    digests = {"search": "a" * 64, "refine": "b" * 64}
    return FrameDetections(
        source="camera-front",
        frame_id="frame-2",
        frame_seq=seq,
        capture_monotonic_ns=capture,
        publish_monotonic_ns=capture + 10_000_000,
        image=ImageInfo(640, 480),
        model=ModelInfo(role, "candidate", 640, 640, "test", digests[role]),
        detections=tuple(detections),
        timing_ms=Timing(1, 2, 1, 0, 4),
    )


def _detection(track, name, score, box):
    return Detection(
        track_id=track,
        class_id=0,
        class_name=name,
        score=score,
        bbox_xyxy_px=box,
        bbox_xyxy_norm=(box[0] / 640, box[1] / 480, box[2] / 640, box[3] / 480),
        position=Position(True, "map", 2.0, 1.0, 0.0, "ground-plane+pose", 0.8),
    )


class CandidateFusionTests(unittest.TestCase):
    def test_same_frame_refine_and_surface_are_bound_but_never_promote(self):
        search = _event("search", [
            _detection("track-000001", "litter", 0.8, (100, 100, 200, 220))
        ])
        refine = _event("refine", [
            _detection("track-000101", "candidate_plastic", 0.9, (105, 105, 198, 218))
        ])
        surface = SurfaceContactEvidence(
            "track-000001", "camera-front", 2, 1_000_000_000,
            "f" * 64, 0.92, 0.85,
        )
        report = fuse_candidate_evidence(
            search,
            refine=refine,
            surface=[surface],
            now_monotonic_ns=1_020_000_000,
        )
        candidate = report["candidates"][0]
        self.assertEqual(candidate["refined_class"], "candidate_plastic")
        self.assertTrue(candidate["traversable_surface"])
        self.assertEqual(
            candidate["missing_promotion_gates"],
            ["within_cleaner_capacity", "hazard_clear"],
        )
        self.assertFalse(candidate["promotion_ready"])
        self.assertFalse(report["motion_authorized"])

    def test_cross_frame_bbox_refinement_is_rejected(self):
        search = _event("search", [
            _detection("track-000001", "litter", 0.8, (100, 100, 200, 220))
        ])
        refine = _event("refine", [], seq=3, capture=1_001_000_000)
        with self.assertRaisesRegex(ValueError, "exact same source frame"):
            fuse_candidate_evidence(
                search, refine=refine, now_monotonic_ns=1_020_000_000
            )

    def test_surface_lineage_and_stale_search_fail_closed(self):
        search = _event("search", [
            _detection("track-000001", "litter", 0.8, (100, 100, 200, 220))
        ])
        stale_surface = SurfaceContactEvidence(
            "track-000001", "camera-front", 1, 999_000_000,
            "f" * 64, 0.9, 0.9,
        )
        with self.assertRaisesRegex(ValueError, "not bound"):
            fuse_candidate_evidence(
                search,
                surface=[stale_surface],
                now_monotonic_ns=1_020_000_000,
            )
        with self.assertRaisesRegex(ValueError, "too stale"):
            fuse_candidate_evidence(
                search,
                now_monotonic_ns=1_300_000_000,
            )


if __name__ == "__main__":
    unittest.main()
