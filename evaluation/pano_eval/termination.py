"""User-requested SR/ATF: visibility and distance only, 15 consecutive invalid frames."""
class FirstFailure:
    def __init__(self, scenario):
        self.scenario = scenario
        self.invalid_streak = 0
        self.fatal_frame = None
        self.reason = None

    def update(self, row):
        if self.fatal_frame is not None:
            return True
        index = int(row["frame"])
        distance = float(row["target_distance_m"])
        limits = self.scenario.get("valid_distance_m", {"min": 0.0, "max": float("inf")})
        profile = self.scenario.get("valid_distance_max_profile_m", [])
        maximum = float(profile[min(index, len(profile) - 1)]) if profile else float(limits["max"])
        collision = bool(row.get("collision", False))
        valid = bool(row.get("erp_visible", False)) and float(limits["min"]) <= distance <= maximum
        self.invalid_streak = 0 if valid else self.invalid_streak + 1
        assert int(self.scenario["invalid_tolerance_frames"]) == 15
        if self.invalid_streak >= 15:
            self.fatal_frame = index
            self.reason = "consecutive_invalid"
            return True
        return False

def annotate_summary(summary, scenario):
    n = int(summary["frames_recorded"])
    horizon = int(scenario["max_observation_frames"])
    fatal = summary["fatal_frame"]
    if fatal is None:
        assert n == horizon, "Incomplete nonterminal episode"
        reason = "horizon_reached"
    else:
        assert n == int(fatal) + 1, "Expected exact first-failure prefix"
        reason = "consecutive_invalid"
    summary.update(termination_mode="uavtrack_sr_atf_targetinit_video_v2", termination_reason=reason,
        evaluation_complete=True, full_horizon_completed=n == horizon,
        early_terminated=n < horizon, tracking_rate_denominator=horizon,
        auxiliary_metric_scope="executed_prefix_through_terminal_frame",
        failure_frame_indexing="zero_based", terminal_frame_included=True)
    return summary
