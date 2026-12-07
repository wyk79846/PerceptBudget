"""Replay the author's PPO on recorded AGX observations without changing a rollout."""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

from evaluate import VENDOR
sys.path[:0] = [str(VENDOR / "ElegantVLA"), str(VENDOR / "policy-deps-py312")]
import numpy as np
import torch
from elegantvla.scheduling.controller import SkipController
from port import invalidate_visual_cache, load_scheduler, with_motion

root = Path(sys.argv[1])
torch.set_num_threads(1)
policy, norm = load_scheduler(VENDOR/"ElegantVLA/checkpoints/gr00t/google_robot")
make_snapshot = with_motion(lambda *_: {})
stats = Counter()
compact = root / "review/replay_inputs.json.gz"
saved = {}
if compact.exists():
    with gzip.open(compact, "rt") as f:
        saved = {b["init"]: b["requests"] for b in json.load(f)}
for line in (root/"episodes.jsonl").read_text().splitlines():
    row = json.loads(line)
    if row["initial_state_index"] in saved:
        requests = saved[row["initial_state_index"]]
    else:
        with gzip.open(Path(row["run"])/"rtc/q10_requests.json.gz", "rt") as f:
            requests = json.load(f)
    old, history, normalized, fixed = (SkipController() for _ in range(4))
    for i, r in enumerate(requests):
        tag = r["elegant"]
        xyz = r["observation_raw_state"][:3]
        rot = np.asarray(r["observation_raw_state"][3:6])
        angle = np.linalg.norm(rot)
        quat = np.r_[np.sinc(angle/(2*np.pi)) * rot/2, np.cos(angle/2)]
        width = abs(np.subtract(*r["observation_raw_state"][-2:]))
        old_motion = {"state":dict(zip(("x","y","z","rx","ry","rz","rw","gripper"),(*xyz,*quat,width)))}
        scaled_motion = {"state":dict(old_motion["state"], gripper=1-np.clip(width/0.08,0,1))}
        fixed_motion = make_snapshot(dict(robot0_eef_pos=xyz, robot0_eef_quat=quat,
                                          robot0_gripper_qpos=r["observation_raw_state"][-2:]), None, True)["elegant_motion"]
        if tag["layout_reset"]:
            old.reset()
            invalidate_visual_cache(fixed)
            stats["layout_resets"] += 1
        if i >= 4 and len(old._eef_position_history) < 4:
            stats["unnecessary_history_loss"] += 1
            if np.linalg.norm(np.subtract(xyz,requests[i-4]["observation_raw_state"][:3])) > .0001:
                stats["lost_with_movement_gt_0.1mm"] += 1
        sims = []
        mask = old.build_backbone_action_mask()
        for ctrl, motion in ((old,old_motion),(history,old_motion),(normalized,scaled_motion),(fixed,fixed_motion)):
            features = ctrl.build_schedule_observation(motion, feature_similarity=tag["similarity"])
            obs = features.as_gym_observation()
            obs["step_progress"][:] = r["observation_step"] / 220
            act = policy.select_action(norm.normalize_obs(obs), mask)
            sims.append((int(act.backbone_action),0 if tag["layout_reset"] else int(act.action_head_action)))
            ctrl.record_motion(motion)
        stats["old_decision_matches_record"] += sims[0] == (tag["backbone"],tag["head"])
        stats["changed_history_only"] += sims[0] != sims[1]
        stats["changed_width_given_history"] += sims[1] != sims[2]
        stats["changed_both"] += sims[0] != sims[2]
        stats["fixed_decision_matches_expected"] += sims[3] == sims[2]
        stats["fixed_motion_window_lost_after_warmup"] += i >= 4 and len(fixed._eef_position_history) < 5
        stats["total"] += 1
        stats["all_motion_inputs_zero_from_short_history"] += len(old._eef_position_history) < 5
        from elegantvla.scheduling.types import BackboneAction
        # Hold masks, visual similarity, and actual environment history at their recorded values.
        old._backbone_cache = old._backbone_middle_cache = True
        old.record_step(use_backbone_cache=tag["stage"]!="full",image_free_skip=tag["stage"]=="image_free",
                        gate_feature=torch.ones(1,1) if tag["stage"]=="full" else None,
                        backbone_action=BackboneAction(tag["backbone"]))
        if tag["stage"] != "image_free":
            image_state=r["model_state"]
        else:
            stats["image_free"]+=1
            stats["image_free_state_changed"] += image_state != r["model_state"]
print(json.dumps(dict(stats),indent=2))
