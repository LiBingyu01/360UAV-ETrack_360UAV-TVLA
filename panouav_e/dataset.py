# PanoUAV-E adaptation
"""PanoUAV-E adaptation: no privileged target fields enter the policy sample."""
from bisect import bisect_right
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os
import json
import numpy as np
from PIL import Image
from .storage import EpisodeStore
from .history import history_config, observation_history_indices, observation_history_metadata


POLICY_KEYS = frozenset({"images", "language", "state", "initial_target", "reference_image",
                         "history_valid_mask", "history_time_offsets"})


@lru_cache(maxsize=8)
def _image_pool(pid, workers):
    # A worker process must never reuse its parent's executor after fork.
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix='panouav-image')


def letterbox(image, resolution):
    """Resolution is [width,height]; preserve the whole image, never target crop."""
    width, height = map(int, resolution)
    if min(width, height) <= 0:
        raise ValueError("Invalid resolution")
    scale = min(width/image.width, height/image.height)
    size = (max(1, round(image.width*scale)), max(1, round(image.height*scale)))
    resized = image.resize(size, Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(resized, ((width-size[0])//2, (height-size[1])//2))
    return np.asarray(canvas)


def policy_observation(sample):
    """Explicit whitelist: never forward metadata, actions, evaluation GT or masks."""
    return {k: sample[k] for k in POLICY_KEYS if k in sample}


class PanoUAVEpisodeDataset:
    def __init__(self, manifest, *, root=None, observation="erp", resolution=(448,224),
                 history_length=1, history_stride=1, tail="mask", include_world_model_targets=False,
                 image_decode_workers=1, history_sampling=None, include_grounding_targets=False,
                 include_reference_image=False, action_horizon=25, target_trajectory_index=None,
                 include_omni_direction_targets=False):
        manifest = Path(manifest).resolve()
        self.root = Path(root).resolve() if root else manifest.parents[2]
        self.records = [json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
        if not self.records:
            raise ValueError(f"Empty split: {manifest}")
        if observation not in ("erp", "perspective"):
            raise ValueError("observation must be erp or perspective")
        if tail not in ("mask", "repeat_last"):
            raise ValueError("Invalid tail strategy")
        self.observation, self.resolution = observation, tuple(resolution)
        self.history_length, self.history_stride = history_length, int(history_stride)
        if self.history_stride < 1 or (history_length is not None and history_length < 1):
            raise ValueError("Invalid history configuration")
        self.history_config = history_config(dict(history_length=history_length,
            history_stride=self.history_stride, history_sampling=history_sampling))
        self.tail, self.include_world_model_targets = tail, include_world_model_targets
        if type(action_horizon) is not int or action_horizon < 1:
            raise ValueError('action_horizon must be a positive integer')
        self.action_horizon = action_horizon
        self.include_grounding_targets = bool(include_grounding_targets)
        self.include_reference_image = bool(include_reference_image)
        self.include_omni_direction_targets = bool(include_omni_direction_targets)
        if self.include_reference_image and observation != "erp":
            raise ValueError("First-frame visual references require ERP observations")
        self.image_decode_workers = int(image_decode_workers)
        if self.image_decode_workers < 1:
            raise ValueError('image_decode_workers must be positive')
        self.ends = np.cumsum([r["num_samples"] for r in self.records]).tolist()
        self._resident_episodes = {}
        self._resident_grounding = {}
        self._resident_references = {}
        self._resident_target_trajectories = {}
        self._resident_omni_directions = {}
        self.target_trajectory_index = None
        if target_trajectory_index is not None:
            from .target_trajectory import SCHEMA, sha256
            index = json.loads((self.root/target_trajectory_index).read_text())
            if index.get('schema') != SCHEMA or sha256(manifest) not in index['manifest_sha256'].values():
                raise ValueError('Target trajectory index must match this manifest and schema')
            if action_horizon != 10:
                raise ValueError('Target trajectory auxiliary task requires horizon 10')
            self.target_trajectory_index = index['episodes']

    def preload_metadata(self, workers=8):
        """Read compact labels and static references once into RAM, never features.

        Complete this before sample workers start. Current ERP pixels remain
        streamed; shared arrays are read-only and samples copy mutable labels.
        """
        archives = set()
        for record in self.records:
            archive = record.get('archive')
            if archive and archive not in archives:
                EpisodeStore(self.root, record).prepare()
                archives.add(archive)
        def read_episode(index):
            arrays = self.episode_arrays(index)
            grounding = self.grounding_arrays(index) if self.include_grounding_targets else {}
            targets = self.target_trajectory_arrays(index) if self.target_trajectory_index is not None else {}
            directions = self.omni_direction_arrays(index) if self.include_omni_direction_targets else {}
            reference = self.reference_image(index) if self.include_reference_image else None
            for array in (*arrays.values(), *grounding.values(), *targets.values(), *directions.values()):
                array.setflags(write=False)
            return index, arrays, grounding, reference, targets, directions
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='panouav-metadata') as pool:
            for index, arrays, grounding, reference, targets, directions in pool.map(read_episode, range(len(self.records))):
                self._resident_episodes[index] = arrays
                if grounding:
                    self._resident_grounding[index] = grounding
                if reference is not None:
                    self._resident_references[index] = reference
                if targets:
                    self._resident_target_trajectories[index] = targets
                if directions:
                    self._resident_omni_directions[index] = directions
        size = sum(a.nbytes for group in (self._resident_episodes, self._resident_grounding,
                                          self._resident_target_trajectories, self._resident_omni_directions)
                   for arrays in group.values() for a in arrays.values())
        size += sum(a.nbytes for a in self._resident_references.values())
        return dict(episodes=len(self.records), resident_bytes=size,
                    static_references=len(self._resident_references), disk_features=False)

    def __len__(self):
        return self.ends[-1]

    @lru_cache(maxsize=8)
    def episode_arrays(self, index):
        if index in self._resident_episodes:
            return self._resident_episodes[index]
        with np.load(self.root/self.records[index]["cache"], allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    @lru_cache(maxsize=8)
    def grounding_arrays(self, index):
        if index in self._resident_grounding:
            return self._resident_grounding[index]
        record = self.records[index]
        if "grounding_cache" not in record:
            raise ValueError("Manifest lacks grounding_cache; rerun tools/prepare_panouav_data.py")
        with np.load(self.root/record["grounding_cache"], allow_pickle=False) as values:
            bbox = values["bbox"]
            bbox_mask = values["bbox_mask"] if "bbox_mask" in values.files else None
        if bbox.ndim != 2 or bbox.shape[1] not in (4, 5):
            raise ValueError("Grounding cache must contain ERP corners or legacy angular boxes")
        if bbox.shape[1] == 5 or bbox_mask is None:
            # Existing caches store angular boxes, whose centers need not equal
            # the annotated pixel-box centers. Read the exact original corners
            # into the bounded episode LRU without rewriting shared data files.
            from .panorama_grounding import normalized_erp_bbox
            annotations = [json.loads(line) for line in
                           EpisodeStore(self.root, record).text("bbox_estimate.jsonl").splitlines()
                           if line.strip()]
            boxes = {int(box["frame"]): box for box in annotations}
            if len(boxes) != len(annotations) or set(boxes) != set(range(len(bbox))):
                raise ValueError("BBox annotations must match every cached frame exactly")
            if bbox.shape[1] == 5:
                bbox = np.stack([normalized_erp_bbox(boxes[frame]) for frame in range(len(bbox))])
            # Visibility is supervision only, never a policy input. Missing or
            # non-boolean flags must not silently turn occluded boxes into labels.
            flags = [boxes[frame].get("erp_visible") for frame in range(len(bbox))]
            if any(type(flag) is not bool for flag in flags):
                raise ValueError("Every bbox annotation requires boolean erp_visible")
            bbox_mask = np.asarray(flags, dtype=bool)
        if not np.isfinite(bbox).all():
            raise ValueError("Grounding bbox contains nonfinite coordinates")
        if bbox_mask.shape != (len(bbox),) or bbox_mask.dtype != np.bool_:
            raise ValueError("Grounding bbox_mask must be boolean with one value per frame")
        return {"bbox": bbox, "bbox_mask": bbox_mask}

    @lru_cache(maxsize=64)
    def reference_image(self, episode):
        if episode in self._resident_references:
            return self._resident_references[episode]
        from .visual_reference import load_reference_image
        image = load_reference_image(self.root, self.records[episode])
        image.setflags(write=False)
        return image

    @lru_cache(maxsize=8)
    def target_trajectory_arrays(self, episode):
        if episode in self._resident_target_trajectories:
            return self._resident_target_trajectories[episode]
        from .target_trajectory import sha256
        record = self.records[episode]
        entry = self.target_trajectory_index[record['episode_id']]
        path = self.root/entry['cache']
        if sha256(path) != entry['cache_sha256']:
            raise ValueError('Audited target trajectory cache changed')
        with np.load(path, allow_pickle=False) as cache:
            values = {k: cache[k] for k in cache.files}
        observations = self.episode_arrays(episode)
        if (not np.array_equal(values['frame_ids'], observations['frame_ids']) or
                not np.array_equal(values['times'], observations['times'])):
            raise ValueError('Target trajectory and observation caches are misaligned')
        return values

    @lru_cache(maxsize=8)
    def omni_direction_arrays(self, episode):
        """Read current-frame target bearings from the audited ERP annotations.

        The labels are training-only.  The policy whitelist never forwards this
        field, and visibility masks the auxiliary loss for occluded targets.
        """
        if episode in self._resident_omni_directions:
            return self._resident_omni_directions[episode]
        record = self.records[episode]
        rows = [json.loads(line) for line in
                EpisodeStore(self.root, record).text("bbox_estimate.jsonl").splitlines()
                if line.strip()]
        arrays = self.episode_arrays(episode)
        count = len(arrays["frame_ids"])
        if len(rows) != count:
            raise ValueError("Omni direction annotations must match every observation frame")
        if not np.array_equal([row['frame'] for row in rows], arrays['frame_ids']):
            raise ValueError("Omni direction frame IDs differ from current observations")
        azimuth = np.asarray([float(row["target_azimuth_deg"]) for row in rows], dtype=np.float32)
        elevation = np.asarray([float(row["target_elevation_deg"]) for row in rows], dtype=np.float32)
        visible = np.asarray([row.get("erp_visible") for row in rows], dtype=object)
        if any(type(value) is not bool for value in visible):
            raise ValueError("Every omni direction annotation requires boolean erp_visible")
        visible = visible.astype(bool)
        if not np.isfinite(azimuth).all() or not np.isfinite(elevation).all():
            raise ValueError("Omni direction annotations contain nonfinite angles")
        if np.any(np.abs(elevation) > 90.0001) or np.any(np.abs(azimuth) > 180.0001):
            raise ValueError("Omni direction angles outside ERP azimuth/elevation bounds")
        radians = np.deg2rad(np.stack([azimuth, elevation], axis=-1))
        vector = np.stack([np.sin(radians[:, 0]), np.cos(radians[:, 0]),
                           np.sin(radians[:, 1]), np.cos(radians[:, 1])], axis=-1).astype(np.float32)
        return {"vector": vector, "mask": visible}

    def locate(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode = bisect_right(self.ends, index)
        return episode, index-(self.ends[episode-1] if episode else 0)

    def __getitem__(self, index):
        episode, local = self.locate(index)
        rec, arrays = self.records[episode], self.episode_arrays(episode)
        frame = int(arrays["sample_indices"][local])
        store = EpisodeStore(self.root, rec)
        timestamps_derived = "times" not in arrays
        if timestamps_derived:
            # Compatibility for pre-history smoke fixtures only. Official caches
            # are regenerated with `times` from the source 10 Hz observation CSV.
            # Frame ids in those legacy fixtures are consecutive observations.
            times = np.asarray(arrays["frame_ids"], dtype=np.float64) * 0.1
        else:
            times = arrays["times"]
        if self.history_config['history_length'] is None:
            history = observation_history_indices(frame, **self.history_config)
            history_valid = np.ones(len(history), dtype=bool)
            history_offsets = (times[np.asarray(history)] - times[frame]).astype(np.float32)
        else:
            history, history_valid, history_offsets = observation_history_metadata(
                frame, times, **self.history_config)
        folder = "frames" if self.observation == "erp" else "perspective_frames"
        future = np.minimum(frame+np.arange(9)*4, len(arrays['actions'])-1) if self.include_world_model_targets else []
        # Repeated padding and the current frame in WAM supervision share the
        # same decoded pixels. Ordered map preserves temporal alignment.
        unique = list(dict.fromkeys(history + list(future)))
        def read_frame(i):
            return letterbox(store.image(f"{folder}/frame_{int(arrays['frame_ids'][i]):06d}.jpg"), self.resolution)
        if self.image_decode_workers > 1 and len(unique) > 1:
            store.prepare()
            pixels = _image_pool(os.getpid(), self.image_decode_workers).map(read_frame, unique)
        else:
            pixels = map(read_frame, unique)
        decoded = dict(zip(unique, pixels))
        images = np.stack([decoded[i] for i in history])
        positions = frame+int(rec["action_label_offset"])+np.arange(self.action_horizon)
        valid = positions < len(arrays["actions"])
        actions = arrays["actions"][np.minimum(positions,len(arrays["actions"])-1)].copy()
        # Keep the actual valid mask even for a model that trains using repeat-last.
        sample = {"images":images,"language":rec["instruction"],"state":arrays["state"][frame].copy(),
                  "actions":actions,"action_mask":valid,"episode_id":rec["episode_id"],
                  "frame_id":int(arrays["frame_ids"][frame]),"initial_target":rec.get("initial_target"),
                  "image_frame_ids":[int(arrays['frame_ids'][i]) for i in history],
                  "history_valid_mask":history_valid.copy(),
                  "history_time_offsets":history_offsets.copy(),
                  "metadata":{"scene":rec["scene"],"task":rec["task"],"units":"m/s",
                              "observation":self.observation,
                              "observation_times_s":times[history].astype(np.float64).tolist(),
                              "timestamps_derived_for_legacy_cache":timestamps_derived,
                              "coordinate_frame":"initial_heading_body_xyz_up","tail_strategy":self.tail}}
        if self.include_world_model_targets:
            # Training-only supervision, never returned by policy_observation().
            future = frame+np.arange(9)*4
            sample["future_video_mask"] = future < len(arrays["actions"])
            future = np.minimum(future,len(arrays["actions"])-1)
            sample["future_video"] = np.stack([decoded[i] for i in future])
        if self.include_reference_image:
            sample["reference_image"] = self.reference_image(episode)
        if self.include_grounding_targets:
            values = self.grounding_arrays(episode)
            sample["grounding"] = {
                "bbox": values["bbox"][frame].copy(),
                "bbox_mask": bool(values["bbox_mask"][frame]),
            }
        if self.target_trajectory_index is not None:
            from .target_trajectory import future_target_positions
            values = self.target_trajectory_arrays(episode)
            positions, target_mask = future_target_positions(values['tracker'], values['target'],
                frame, rec['initial_yaw_rad'], self.action_horizon)
            sample['target_trajectory'] = dict(positions=positions, mask=target_mask)
        if self.include_omni_direction_targets:
            values = self.omni_direction_arrays(episode)
            sample['omni_direction'] = {
                'vector': values['vector'][frame].copy(),
                'mask': bool(values['mask'][frame]),
            }
        return sample

    def evaluation_metadata(self, index):
        episode, local = self.locate(index)
        rec = self.records[episode]
        frame = int(self.episode_arrays(episode)["sample_indices"][local])
        with np.load(self.root/rec["evaluation_cache"],allow_pickle=False) as z:
            return {k: z[k][frame].item() for k in z.files}
