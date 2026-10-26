from introspect.sim.metadrive_backend import MetaDriveBackend, MetaDriveConfig
import sys
cfg = MetaDriveConfig(ego_speed_kmh=50, pedestrians_on_reset=int(sys.argv[1]), pedestrians_per_respawn=int(sys.argv[1]) // 2)
with MetaDriveBackend(cfg, rng_seed=7) as sim:
    for seed in [int(a) for a in sys.argv[2:]] or range(900, 906):
        sim.reset(seed)
        for t in range(1, 301):
            sim.step(); ego = sim.env.agent
            if ego.crash_vehicle or ego.crash_object or ego.crash_human:
                print(seed, "t", t, "vehicle", ego.crash_vehicle, "object", ego.crash_object, "human", ego.crash_human, "speed", round(ego.speed, 1)); break
        else:
            print(seed, "no crash in 300 steps")
