"""Local clearance control and a planar hull-envelope audit."""

import numpy as np

HULL_HALF_SIZE = np.array((.405, .192))
HULL_CENTER_OFFSET = .035
APPROACH_RADIUS = 2.20
PASS_RADIUS = 1.80


def course_to_targets(position, velocity, targets, heading, extent):
    """Yield to measured nearby hulls without changing the gateway targets."""
    forward = np.column_stack((np.cos(heading), np.sin(heading)))
    delta = np.clip(targets, .48, extent-.48) - position
    length = np.linalg.norm(delta, axis=1)
    course = delta / np.maximum(length[:, None], 1e-12)
    away = position[:, None, :] - position[None, :, :]
    distances = np.linalg.norm(away, axis=2)
    np.fill_diagonal(distances, np.inf)
    # Also act on near-future clearance when vessels are converging.
    projected = position + .95 * velocity
    separation = np.linalg.norm(projected[:, None, :] - projected[None, :, :], axis=2)
    np.fill_diagonal(separation, np.inf)
    nearest = np.minimum(distances, separation)
    bearing = away / distances[:, :, None]
    pressure = np.clip((APPROACH_RADIUS-nearest)/(APPROACH_RADIUS-1.35), 0, 1)
    outward = np.sum(bearing * pressure[:, :, None]**2, axis=1)
    ahead = np.sum(-bearing * course[:, None, :], axis=2) > .0
    passing = np.clip((PASS_RADIUS-nearest)/(PASS_RADIUS-1.35), 0, 1) * ahead
    tangent = np.stack((-bearing[:, :, 1], bearing[:, :, 0]), axis=-1)
    course += 3.4*outward + 1.10*np.sum(tangent * passing[:, :, None], axis=1)
    course /= np.maximum(np.linalg.norm(course, axis=1)[:, None], 1e-12)

    points_toward = np.sum(-bearing*forward[:, None, :], axis=2) > .075
    bow_clearance = np.min(np.where(points_toward, nearest, np.inf), axis=1)
    gate = np.clip((bow_clearance-1.63)/.54, 0, 1)
    desired = 16.5*np.minimum(1, length/.24)*gate
    surge = np.einsum("ij,ij->i", velocity, forward)
    # Braking starts outside the keep-out radius. Turn effort and longitudinal
    # force are allocated separately so a large yaw request cannot add surge.
    brake = (bow_clearance<1.65)&(surge>.018)
    desired = np.where(brake, -np.clip(10+(1.65-bow_clearance)*16,10,19), desired)
    return course, desired, length, bow_clearance



def differential_request(course, heading, velocity, surge_speed, yaw_rate, desired, distance, validity):
    """Allocate turning before surge and coast down before sharp course changes."""
    error = np.remainder(np.arctan2(course[1],course[0])-heading+np.pi,2*np.pi)-np.pi
    pivot = abs(error) > np.deg2rad(25)
    approaching = np.linalg.norm(velocity) > .060 and surge_speed > .045
    course_error = np.remainder(np.arctan2(velocity[1],velocity[0])-heading+np.pi,2*np.pi)-np.pi
    if distance <= .035 and desired >= 0:
        return np.zeros(2), False
    if desired < 0 or pivot and approaching:
        # Hold the measured course while taking off forward speed. Once nearly
        # stationary, the differential can pivot toward the new course.
        turn_error = course_error if approaching else error
        mean = -min(.006*desired**2 if desired < 0 else 1.30, 13*max(0.,surge_speed-.025))
    else:
        turn_error = error
        gate = np.clip((np.deg2rad(25)-abs(error))/np.deg2rad(17),0,1)
        mean = .006*(desired*gate)**2
    if np.linalg.norm(velocity) > .035 and surge_speed > .025:
        # Trim lateral course slip before validity ends, while thrust can
        # still be applied. Maintain full stop authority when yielding.
        blend = np.clip((1.1-validity)/.80,0,1)
        turn_error += blend * (course_error-turn_error)
    turn = np.clip(3.5*turn_error-1.60*yaw_rate,-2.10,2.10)
    mean = np.clip(mean,-2.166+abs(turn),3.75-abs(turn))
    return np.array((mean-turn,mean+turn)), pivot


def hull_clearance(position, heading):
    """Return closest center spacing and count overlapping projected hull bounds."""
    forward = np.column_stack((np.cos(heading), np.sin(heading)))
    left = np.column_stack((-forward[:, 1], forward[:, 0]))
    axes = np.stack((forward,left),axis=1)
    center = position + HULL_CENTER_OFFSET*forward
    i,j = np.triu_indices(len(position),1)
    distance = np.linalg.norm(position[i]-position[j],axis=1)
    near = distance<.98
    if not np.any(near):
        return float(distance.min()),0
    i,j = i[near],j[near]
    basis = np.concatenate((axes[i],axes[j]),axis=1)
    projected = np.abs(np.einsum("kud,kd->ku",basis,center[j]-center[i]))
    ri = np.abs(np.einsum("kud,kvd->kuv",basis,axes[i]))@HULL_HALF_SIZE
    rj = np.abs(np.einsum("kud,kvd->kuv",basis,axes[j]))@HULL_HALF_SIZE
    overlaps = np.all(projected<ri+rj-1e-5,axis=1)
    return float(distance.min()),int(overlaps.sum())
