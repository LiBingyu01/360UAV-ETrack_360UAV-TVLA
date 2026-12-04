"""Spatial route coverage, to reject slow captures that never reach the end."""
import math

def route_coverage(reference, actual):
    points=[(r['position']['x'],r['position']['y']) for r in reference]
    arc=[0.0]
    for a,b in zip(points,points[1:]):arc.append(arc[-1]+math.dist(a,b))
    progress=0
    for row in actual:
        p=(row['position']['x'],row['position']['y'])
        lo=max(0,progress-3);hi=min(len(points),progress+60)
        progress=max(progress,min(range(lo,hi),key=lambda i:math.dist(points[i],p)))
    return dict(reference_length_m=arc[-1],achieved_length_m=arc[progress],fraction=arc[progress]/arc[-1] if arc[-1] else 1.0,final_reference_index=progress)
