from __future__ import annotations

import unittest

from cleaner_vision.tracker import CandidateDetection, IouTracker


def candidate(box=(10.0, 10.0, 30.0, 30.0), class_id=0, name="litter") -> CandidateDetection:
    return CandidateDetection(class_id, name, 0.9, box)


class TrackerTests(unittest.TestCase):
    def test_track_id_is_stable_across_overlapping_frames(self) -> None:
        tracker = IouTracker(iou_threshold=0.3)
        first = tracker.update([candidate()], image_width=100, image_height=100)
        second = tracker.update(
            [candidate((12.0, 11.0, 32.0, 31.0))], image_width=100, image_height=100
        )
        self.assertEqual(first[0].track_id, second[0].track_id)

    def test_motion_prediction_keeps_id_when_small_box_does_not_overlap(self) -> None:
        tracker = IouTracker(iou_threshold=0.3)
        first = tracker.update(
            [candidate((70.0, 40.0, 80.0, 50.0))], image_width=200, image_height=100
        )
        second = tracker.update(
            [candidate((58.0, 40.0, 68.0, 50.0))], image_width=200, image_height=100
        )
        third = tracker.update(
            [candidate((45.0, 40.0, 55.0, 50.0))], image_width=200, image_height=100
        )
        self.assertEqual(first[0].track_id, second[0].track_id)
        self.assertEqual(second[0].track_id, third[0].track_id)

    def test_class_change_allocates_new_track(self) -> None:
        tracker = IouTracker()
        first = tracker.update([candidate()], image_width=100, image_height=100)
        second = tracker.update(
            [candidate(class_id=1, name="fallen_leaf")], image_width=100, image_height=100
        )
        self.assertNotEqual(first[0].track_id, second[0].track_id)

    def test_expired_track_is_not_reidentified(self) -> None:
        tracker = IouTracker(max_missed_frames=1)
        first = tracker.update([candidate()], image_width=100, image_height=100)
        tracker.update([], image_width=100, image_height=100)
        tracker.update([], image_width=100, image_height=100)
        last = tracker.update([candidate()], image_width=100, image_height=100)
        self.assertNotEqual(first[0].track_id, last[0].track_id)

    def test_role_specific_starting_id_prevents_cross_model_collision(self) -> None:
        search = IouTracker(starting_id=1)
        leaf = IouTracker(starting_id=1_000_001)
        search_id = search.update([candidate()], image_width=100, image_height=100)[0].track_id
        leaf_id = leaf.update([candidate()], image_width=100, image_height=100)[0].track_id
        self.assertEqual(search_id, "track-000001")
        self.assertEqual(leaf_id, "track-1000001")
        self.assertNotEqual(search_id, leaf_id)

    def test_invalid_starting_id_fails_closed(self) -> None:
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                IouTracker(starting_id=value)


if __name__ == "__main__":
    unittest.main()
