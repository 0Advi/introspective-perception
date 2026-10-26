import sys, numpy as np
from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig, Pedestrian
with MetaDriveBackend(MetaDriveConfig(ego_speed_kmh=50), rng_seed=7) as sim:
    for seed in [int(a) for a in sys.argv[1:]]:
        sim.reset(seed)
        for t in range(1, 301):
            sim.step(); ego = sim.env.agent
            if ego.crash_human:
                fwd = np.array(ego.heading); left = np.array([-fwd[1], fwd[0]]); p0 = np.array(ego.position)
                for oid, o in sim.env.engine.get_objects().items():
                    if isinstance(o, Pedestrian):
                        rel = np.array(o.position) - p0
                        if np.linalg.norm(rel) < 8:
                            print(seed, t, "ped lon/lat", (rel @ fwd).round(2), (rel @ left).round(2), "walker", oid in sim._walkers,
                                  "ped vel", np.round(o.velocity, 2), "ego v", round(ego.speed, 1), "steer", round(ego.steering, 2))
                break
