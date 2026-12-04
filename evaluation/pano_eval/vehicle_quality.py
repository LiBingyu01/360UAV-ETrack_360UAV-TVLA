"""Conservative vehicle roll checks; passing is not a visual quality verdict."""
import math


def vehicle_roll_audit(rows, observation_hz):
    rolls = [float(row['roll']) for row in rows]
    if not rolls or not all(math.isfinite(v) for v in rolls):
        raise ValueError('Missing or non-finite vehicle roll telemetry')
    rate = max((abs((b-a+180) % 360-180)*observation_hz
                for a, b in zip(rolls, rolls[1:])), default=0.0)
    peak = max(abs(v) for v in rolls)
    return dict(max_abs_roll_deg=peak, max_roll_rate_deg_s=rate,
                passed=peak <= 5.0 and rate <= 30.0,
                limits=dict(max_abs_roll_deg=5.0, max_roll_rate_deg_s=30.0))


def fleet_roll_audit(actor_rows, blueprints, observation_hz):
    """Check target and distractor vehicles without treating walkers as vehicles."""
    if len(actor_rows) != len(blueprints):
        raise ValueError('Actor telemetry does not match scenario actors')
    audits = {str(i): vehicle_roll_audit(rows, observation_hz)
              for i, (rows, blueprint) in enumerate(zip(actor_rows, blueprints))
              if blueprint.startswith('vehicle.')}
    failed = [int(i) for i, audit in audits.items() if not audit['passed']]
    return dict(passed=not failed, failed_actor_indices=failed, actors=audits)
