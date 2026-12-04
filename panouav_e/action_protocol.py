"""Matched action/input protocol for pi0, pi05 and the spatial/temporal variants."""

TARGET_AUX_WEIGHT_VALUES = {
    'pi05_history_target_aux_w0p01': 0.01,
    'pi05_history_target_aux_w0p5': 0.5,
    'pi05_history_target_aux_w2': 2.0,
}
TARGET_AUX_WEIGHT_MODELS = tuple(TARGET_AUX_WEIGHT_VALUES)
HISTORY_LENGTH_MODELS = tuple(f'pi05_history_target_aux_h{length}' for length in (1,2,3,5,9))
NO_REFERENCE_BASELINES = {'pi05_wo_reference': 'pi05', 'pi0_wo_reference': 'pi0'}
ALIGNED_PI0_MODELS = ('pi0', 'pi0_wo_reference', 'pi0_history_target_aux')
ALIGNED_PI05_MODELS = ('pi05', 'pi05_wo_reference', 'pi05_ours', 'pi05_ours_history', 'pi05_only_history', 'pi05_history_target_aux', 'pi05_history_target_omini_aux', 'pi05_ours_only_ERP', 'pi05_ours_only_Bbox', 'pi05_ours_only_bbox_history', 'pi05_ours_only_sphere_pos', *HISTORY_LENGTH_MODELS, *TARGET_AUX_WEIGHT_MODELS)
ALIGNED_OPENPI_MODELS = (*ALIGNED_PI0_MODELS, *ALIGNED_PI05_MODELS)
ALIGNED_WAM_MODELS = ('fastwam', 'openwam_alpha')
ALIGNED_TRAINING_MODELS = (*ALIGNED_OPENPI_MODELS, 'omtrackvla', *ALIGNED_WAM_MODELS)
# The ERP direction grid is an experimental visual cue.  It belongs only to
# the proposed spatial models; pi0 and pi05 are clean-input baselines.
ERP_GRID_MODELS = ('pi05_ours', 'pi05_ours_history', 'pi05_ours_only_ERP')
SPHERE_POS_MODELS = ('pi05_ours_only_sphere_pos',)
# A fixed ERP prompt and a learned BBox auxiliary head are independent ablations.
BBOX_SUPERVISED_MODELS = ('pi05_ours', 'pi05_ours_history', 'pi05_ours_only_Bbox', 'pi05_ours_only_bbox_history')
# Temporal fusion is independent of the static ERP prompt.
TEMPORAL_OPENPI_MODELS = ('pi0_history_target_aux', 'pi05_ours_history', 'pi05_ours_only_bbox_history', 'pi05_only_history', 'pi05_history_target_aux', 'pi05_history_target_omini_aux', *HISTORY_LENGTH_MODELS, *TARGET_AUX_WEIGHT_MODELS)
TARGET_TRAJECTORY_MODELS = ('pi0_history_target_aux', 'pi05_history_target_aux', 'pi05_history_target_omini_aux', *HISTORY_LENGTH_MODELS, *TARGET_AUX_WEIGHT_MODELS)
OMNI_DIRECTION_MODELS = ('pi05_history_target_omini_aux',)


def action_horizon(model_name):
    return 10 if model_name in ALIGNED_TRAINING_MODELS else 25


def ours_action_loss_config():
    return dict(type='sampled_action_mae', units='m/s', supervised_steps=10,
                denoising_steps=10, reduction='mean_over_valid_future_steps_and_xyz')


def ours_action_supervision_contract():
    return dict(schema='sampled_future10_physical_mae_v1', **ours_action_loss_config(),
                prediction='final_generated_action_chunk', expert_actions_enter_sampler=False,
                gradient_through_all_denoising_steps=True, action_label_offset=1)
