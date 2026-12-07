"""Host-paced joint interpolation for firmware with fixed 20 ms MOVE timing."""
import math


def smooth_targets(start, targets, duration_ms, interval_s=.12):
    count=max(1,math.ceil(duration_ms/1000/interval_s))
    for index in range(1,count+1):
        t=index/count
        fraction=t*t*(3-2*t)
        yield {joint:round(start[joint]+(goal-start[joint])*fraction)
               for joint,goal in targets.items()}
