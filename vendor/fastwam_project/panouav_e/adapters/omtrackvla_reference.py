"""OmTrackVLA-only, persistent appearance instructions from external sidecars.

The common manifests and source episodes remain read-only. Target identity is
resolved before the policy boundary; only ordinary instruction text is sent to
the native model. Annotation-model features and GT positions are never inputs.
"""
from pathlib import Path
import hashlib
import json
import re

from panouav_e.dataset import PanoUAVEpisodeDataset


SCHEMA = 'omtrackvla_first_frame_appearance_v1'
DEFAULT_PATH = 'data/panouav_e/omtrackvla_reference/references.jsonl'
SUFFIX = (' Keep tracking the same target while maintaining a fixed UAV heading. '
          'Reacquire that target after temporary occlusion.')


def appearance_instruction(description):
    if not isinstance(description, str):
        raise ValueError('A target appearance description is required')
    description = description.strip().rstrip('.')
    if (not description.startswith('the ') or not 2 <= len(description.split()) <= 45
            or not description.isascii() or '\n' in description):
        raise ValueError('Expected a short English target noun phrase beginning with "the"')
    if re.search(r'\b(actor|blueprint|bbox|bounding|rectangle|highlighted|marked|frame|image|nearest|closest)\b', description, re.I):
        raise ValueError('The target description must contain visible appearance only')
    return 'Follow '+description+'.'+SUFFIX


def validate_policy_instruction(text):
    """Reject the old instruction that refers to an image the native model never sees."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError('OmTrackVLA requires an appearance-based instruction')
    if re.search(r'\b(initial reference|reference frame|reference image|designated target|bounding box|bbox)\b|carla_actor_', text, re.I):
        raise ValueError('OmTrackVLA requires a persistent appearance description; '
                         'use its external reference sidecar, not initial coordinates or an unseen reference image')
    return text


class AppearanceReferences:
    def __init__(self, path):
        self.path = Path(path).resolve()
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.rows = {}
        for line in raw.decode().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            episode = row['episode_id']
            if episode in self.rows:
                raise ValueError(f'Duplicate target reference: {episode}')
            if row.get('schema') != SCHEMA or row.get('source',{}).get('frame') != 0:
                raise ValueError('Appearance references must use the frame-zero schema')
            if row.get('status') not in ('auto_annotated','reviewed','ambiguous'):
                raise ValueError(f'Unresolved appearance annotation: {episode}')
            if type(row.get('ambiguous')) is not bool:
                raise ValueError('Every appearance annotation must report ambiguity')
            if row.get('instruction') != appearance_instruction(row.get('description')):
                raise ValueError(f'Appearance instruction differs from its recorded description: {episode}')
            validate_policy_instruction(row['instruction'])
            self.rows[episode] = row
        if not self.rows:
            raise ValueError('Empty appearance-reference sidecar')

    def instruction(self, record):
        try:
            row = self.rows[record['episode_id']]
        except KeyError as error:
            raise ValueError(f'Missing appearance reference: {record["episode_id"]}') from error
        if row['split'] != record['split']:
            raise ValueError('Appearance-reference split mismatch')
        box = record.get('initial_target',{})
        if box.get('frame') != 0:
            raise ValueError('Missing frame-zero target initialization')
        expected = {key:box[key] for key in ('x1','y1','x2','y2','wraps_seam','image_size')}
        if row['source']['bbox'] != expected:
            raise ValueError('Appearance reference belongs to a different initial target')
        return row['instruction']

    def contract(self):
        return dict(schema=SCHEMA, sha256=self.sha256, episodes=len(self.rows),
            source_frames=[0], persistent_per_episode=True, input='native_instruction_text',
            ambiguous_episodes=sum(r['ambiguous'] for r in self.rows.values()),
            policy_receives_bbox=False, policy_receives_reference_image=False,
            current_gt_used=False, hidden_simulator_attributes_used=False)

    def snapshot(self, output):
        """Bind checkpoints to exactly the text used for their training."""
        path = Path(output)/'target_appearance_references.jsonl'
        data = self.path.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.sha256:
            raise ValueError('Reference sidecar changed after loading')
        if path.exists() and path.read_bytes() != data:
            raise ValueError('Cannot replace references in an existing training run')
        path.write_bytes(data)
        return path


class OmTrackVLAEpisodeDataset(PanoUAVEpisodeDataset):
    def __init__(self, manifest, *, appearance_references=None, **kwargs):
        super().__init__(manifest, **kwargs)
        if self.include_reference_image or self.include_grounding_targets:
            raise ValueError('OmTrackVLA uses only native language target designation')
        source = appearance_references or self.root/DEFAULT_PATH
        self.appearance_references = source if isinstance(source,AppearanceReferences) else AppearanceReferences(source)
        # These are new in-memory dictionaries; source JSONL files are never rewritten.
        self.records = [dict(r, instruction=self.appearance_references.instruction(r)) for r in self.records]

    def __getitem__(self, index):
        sample = super().__getitem__(index)
        # Even the legal initial bbox is unnecessary once converted into text.
        sample.pop('initial_target', None)
        return sample
