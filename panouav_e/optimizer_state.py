# PanoUAV-E adaptation
"""Keep native Torch schedulers bound to the optimizer actually doing updates."""


def bind_native_scheduler(scheduler, optimizer):
    # Accelerate maps AdamW to DeepSpeedCPUAdam. The old and new optimizers
    # initially share group dicts, hiding the stale reference until load_state_dict
    # replaces CPUAdam.param_groups on resume. Retain the scheduler and its state.
    while hasattr(scheduler, 'scheduler'):
        scheduler = scheduler.scheduler
    while hasattr(optimizer, 'optimizer'):
        optimizer = optimizer.optimizer
    rates = scheduler.get_last_lr()
    if len(rates) != len(optimizer.param_groups):
        raise ValueError('Scheduler and native optimizer group counts differ')
    scheduler.optimizer = optimizer
    for group, rate in zip(optimizer.param_groups, rates):
        group['lr'] = rate

