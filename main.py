from __future__ import annotations

"""Example simulation run for environmental policy scenario.

Creates 6 agents (media, policymakers, activists, conservatives, citizens, business),
sets initial beliefs and trust links, and runs for several ticks. Logs are written
to `logs/sim_log.jsonl`.
"""

from social_sim.world import SimulationWorld
from social_sim.utils.group_configs import default_group_configs, agents_from_configs


def build_world() -> SimulationWorld:
    configs = default_group_configs()
    # Use all predefined configs to include influencers, bots, brands, trolls, fact-checkers
    agents = agents_from_configs(configs)
    world = SimulationWorld(agents=agents)
    return world


if __name__ == "__main__":
    world = build_world()
    world.run(ticks=6)
    metrics = world.compute_metrics()
    print("Final Metrics:")
    for k, v in metrics.items():
        print(f"- {k}: {v:.4f}")