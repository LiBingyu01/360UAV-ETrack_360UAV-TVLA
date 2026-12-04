"""Matched training settings, retaining OmTrackVLA's native direct action regression."""
import math
import numpy as np

from .epoch_sampling import epoch_update_indices


def action_contract():
    return dict(schema='omtrackvla_future10_physical_mae_v1',type='direct_action_mae',
        units='m/s',supervised_steps=10,reduction='mean_over_valid_future_steps_and_xyz',
        prediction='native_planner_direct_action_chunk',action_label_offset=1,
        expert_actions_enter_model=False,loss_weight=1.0)


def learning_rate(step,total_steps,peak=2.5e-5):
    """Match OpenPI's warmup_cosine_decay_schedule, including its first update."""
    warmup=max(1,min(1000,total_steps//30))
    initial=peak/(warmup+1)
    if step < warmup:
        return initial+(peak-initial)*step/warmup
    fraction=min(1.,max(0.,(step-warmup)/max(total_steps-warmup,1)))
    return peak*(.1+.9*.5*(1.+math.cos(math.pi*fraction)))


def rank_update(order,position,*,world,rank,batch,accumulation):
    if not 0 <= rank < world or min(world,batch,accumulation)<1:
        raise ValueError('Invalid distributed training dimensions')
    indices,valid,end=epoch_update_indices(order,position,world*batch*accumulation)
    shape=(accumulation,world,batch)
    return indices.reshape(shape)[:,rank,:],valid.reshape(shape)[:,rank,:],end
