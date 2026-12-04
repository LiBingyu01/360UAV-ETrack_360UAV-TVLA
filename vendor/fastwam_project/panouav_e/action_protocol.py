"""Matched action/input protocol for pi0, pi05 and the spatial/temporal variants."""

ALIGNED_PI05_MODELS = ('pi05', 'pi05_ours', 'pi05_ours_history', 'pi05_only_history', 'pi05_ours_only_ERP', 'pi05_ours_only_Bbox', 'pi05_ours_only_bbox_history', 'pi05_ours_only_sphere_pos')
ALIGNED_OPENPI_MODELS = ('pi0', *ALIGNED_PI05_MODELS)
ALIGNED_WAM_MODELS = ('fastwam', 'openwam_alpha')
ALIGNED_TRAINING_MODELS = (*ALIGNED_OPENPI_MODELS, 'omtrackvla', *ALIGNED_WAM_MODELS)
# The ERP direction grid is an experimental visual cue.  It belongs only to
# the proposed spatial models; pi0 and pi05 are clean-input baselines.
ERP_GRID_MODELS = ('pi05_ours', 'pi05_ours_history', 'pi05_ours_only_ERP')
SPHERE_POS_MODELS = ('pi05_ours_only_sphere_pos',)
# A fixed ERP prompt and a learned BBox auxiliary head are independent ablations.
BBOX_SUPERVISED_MODELS = ('pi05_ours', 'pi05_ours_history', 'pi05_ours_only_Bbox', 'pi05_ours_only_bbox_history')
# Temporal fusion is independent of the static ERP prompt.
TEMPORAL_OPENPI_MODELS = ('pi05_ours_history', 'pi05_ours_only_bbox_history', 'pi05_only_history')


def action_horizon(model_name):
    return 10 if model_name in ALIGNED_TRAINING_MODELS else 25


def ours_action_loss_config():
    return dict(type='sampled_action_mae', units='m/s', supervised_steps=10,
                denoising_steps=10, reduction='mean_over_valid_future_steps_and_xyz')


def ours_action_supervision_contract():
    return dict(schema='sampled_future10_physical_mae_v1', **ours_action_loss_config(),
                prediction='final_generated_action_chunk', expert_actions_enter_sampler=False,
                gradient_through_all_denoising_steps=True, action_label_offset=1)
