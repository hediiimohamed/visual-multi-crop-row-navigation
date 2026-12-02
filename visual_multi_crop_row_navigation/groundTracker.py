#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Crop row tracking on the ground plane.
#
# Plant centers detected in the image are projected onto the ground and kept, per
# row, in the odom frame (fixed in the field). Each row line is fitted on its last
# plants instead of on the current image only, and every estimate is checked in
# metres: a crop row cannot move sideways by more than a few centimetres between
# two images, and the robot is never further than half a furrow from the lane.
import math
import numpy as np


class GroundProjector:
    """Pinhole camera looking at a flat ground, robot frame: x forward, y left, z up."""

    def __init__(self, forward, lateral, height, tilt, yaw=0.0, roll=0.0):
        self.c = np.array([forward, lateral, height], dtype=float)
        # tilt < 0: pitched down (camera_tilt parameter); pitch > 0 is nose down in ROS.
        # yaw > 0: camera turned left, roll > 0: right side down (ROS rpy, applied roll first)
        p = -tilt
        Ry = np.array([[math.cos(p), 0.0, math.sin(p)],
                       [0.0, 1.0, 0.0],
                       [-math.sin(p), 0.0, math.cos(p)]])
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                       [math.sin(yaw), math.cos(yaw), 0.0],
                       [0.0, 0.0, 1.0]])
        Rx = np.array([[1.0, 0.0, 0.0],
                       [0.0, math.cos(roll), -math.sin(roll)],
                       [0.0, math.sin(roll), math.cos(roll)]])
        self.R = Rz @ Ry @ Rx
        self.K = None

    def setIntrinsics(self, fx, fy, cx, cy):
        self.K = (fx, fy, cx, cy)

    def pixelToGround(self, u, v, maxRange=15.0):
        """pixels (u right, v down) -> ground points (x, y) in the robot frame, NaN above the horizon"""
        fx, fy, cx, cy = self.K
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        # optical (x right, y down, z forward) -> camera body (x forward, y left, z up)
        d = np.vstack([np.ones_like(u), -(u - cx) / fx, -(v - cy) / fy])
        d = self.R @ d
        with np.errstate(divide='ignore', invalid='ignore'):
            s = np.where(d[2] < -1e-6, -self.c[2] / d[2], np.nan)
        x, y = self.c[0] + s * d[0], self.c[1] + s * d[1]
        far = np.hypot(x - self.c[0], y - self.c[1]) > maxRange
        x[far], y[far] = np.nan, np.nan
        return x, y

    def groundToPixel(self, x, y):
        fx, fy, cx, cy = self.K
        p = np.vstack([np.asarray(x, dtype=float), np.asarray(y, dtype=float),
                       np.zeros(np.size(x))]) - self.c[:, None]
        b = self.R.T @ p
        return cx - fx * b[1] / b[0], cy - fy * b[2] / b[0]


def toOdom(pose, x, y):
    px, py, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return px + c * x - s * y, py + s * x + c * y


def toRobot(pose, x, y):
    px, py, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = x - px, y - py
    return c * dx + s * dy, -s * dx + c * dy


def curveAt(f, x):
    """y of the curve f = (a, b, c) at x"""
    return f[0] + f[1] * x + f[2] * x ** 2


def fitLine(x, y, w):
    """weighted least squares y = a + b*x (rows run along the robot x axis), refitted once
    without the outliers (leaves sticking out, a weed next to the row)"""
    a, b, _ = fitCurve(x, y, w, 0.0)
    return a, b


def fitCurve(x, y, w, maxCurvature, minSpan=2.5):
    """same as fitLine, y = a + b*x + c*x^2: wavy rows bend over the metres of history.
    The bend is fitted only on points spread over minSpan metres, |2c| <= maxCurvature"""
    quadratic = maxCurvature > 0 and len(x) >= 8 and np.ptp(x) >= minSpan
    cMax = maxCurvature / 2

    def lsq(m):
        sw = np.sqrt(w[m])
        cols = [np.ones(np.count_nonzero(m)), x[m]]
        if not quadratic:
            a, b = np.linalg.lstsq(np.c_[cols[0], cols[1]] * sw[:, None], y[m] * sw, rcond=None)[0]
            return a, b, 0.0
        a, b, c = np.linalg.lstsq(np.c_[cols[0], cols[1], x[m] ** 2] * sw[:, None], y[m] * sw, rcond=None)[0]
        if abs(c) > cMax:
            # sharper than any crop row: keep the largest bend allowed, refit the rest
            c = math.copysign(cMax, c)
            a, b = np.linalg.lstsq(np.c_[cols[0], cols[1]] * sw[:, None], (y[m] - c * x[m] ** 2) * sw, rcond=None)[0]
        return a, b, c
    m = np.ones(len(x), dtype=bool)
    a, b, c = lsq(m)
    if len(x) >= 6:
        r = np.abs(y - (a + b * x + c * x ** 2))
        keep = r <= max(2.5 * 1.4826 * np.median(r), 0.02)
        if np.count_nonzero(keep) >= 3 and not keep.all():
            a, b, c = lsq(keep)
    return a, b, c


def bandSupport(x, u, places, furrow, x0):
    """per lateral place (u: lateral of each plant from the lane center line): the plants within a
    quarter furrow of it, and the length of row they cover, as the number of 0.25 m steps from x0
    holding some (a crop row covers the whole view, a weed patch a part of it)"""
    steps = np.floor((np.asarray(x) - x0) / 0.25)
    out = []
    for o in places:
        m = np.abs(u - o) < 0.25 * furrow
        out.append((np.count_nonzero(m), len(np.unique(steps[m]))))
    return np.array(out, dtype=float).reshape(-1, 2)


class RowTracker:

    def __init__(self, projector, params):
        self.projector = projector
        self.p = params
        self.forgetLane()
        self.reset()

    def forgetLane(self):
        """new row: forget the lane found before"""
        self.lane = None
        self.cropWidthRef = None    # mean crop width of the lane rows (see _weakRow)
        self.laneRowsFound = 0      # rows of the lane found at the start of this row (laneRows 0: measured)
        self.initialized = False
        self.candidates = []        # lanes found in the last images, before confirmation
        self.boxWeeds = np.zeros((0, 2))   # vision box (cameras under the robot): weeds / crops in odom
        self.boxCrops = np.zeros((0, 2))
        self.offLaneFrames = 0      # init images in a row finding the lane with the robot too far from it
        self.laneEdges = (False, False)   # wheel path (right, left of the lane) seen empty at the start of the row
        self.edgeInit = (False, False)

    def reset(self):
        # lane of this row (row offsets, furrow, last center in odom), kept across a recovery
        # so that the rows found again are matched to the same lane
        if getattr(self, 'initialized', False):
            self.lane = (list(self.laneOffsets), self.furrowWidth, self.centerOdom)
        self.initialized = False
        self.rows = []              # per row: {'pts': N x 4 [x_odom, y_odom, weight, odometer seen]}
        self.offsets = []           # lateral position of each row w.r.t. the lane center
        self.laneOffsets = []       # all rows of the lane (also those not found again after a loss)
        self.furrowWidth = None
        self.odometer = 0.0
        self.lastPose = None
        self.center = None          # (a, b): lane center, y = a at xRef with slope b, robot frame
        self.curvature = 0.0        # bend c of the lane center: y = a + b*(x - xRef) + c*(x - xRef)^2
        self.centerOdom = None      # same line in the odom frame: (x, y, direction)
        self.badFrames = 0
        self.status = 'not initialized'
        self.laneConflict = None   # set by _matchLane: the whole lane seen away from the lane followed
        self.offLane = None        # set by _findLane: lane found, the robot further from it than tracking allows
        self.noPlantAhead = 0      # images in a row without row plants in the far half of the view
        self.plantAhead = 0        # images in a row with some
        self.noPlantSeen = 0       # images in a row without any row plant in the whole view
        self.lastAheadOdometer = 0.0   # odometer when row plants were last seen ahead
        self.cropSupport = None    # per row, over the last metre: [ground width sum, points] of its plants
        self.edgeFrames = 0        # images with a crop row past a lane edge, since the last one checked clear

    # ------------------------------------------------------------------ geometry
    def viewRange(self, imgHeight, topOffset):
        """ground x of the nearest and farthest tracked image rows, along the image center"""
        cx = self.projector.K[2]
        x, _ = self.projector.pixelToGround([cx, cx], [imgHeight - 1, topOffset])
        return x[0], x[1]

    def lineToImage(self, a, b, xNear, xFar):
        """robot-frame ground line -> image line x_pix = m*y_pix + c, as [c, m] (CropRows layout)"""
        u, v = self.projector.groundToPixel([xNear, xFar], [a + b * xNear, a + b * xFar])
        m = (u[1] - u[0]) / (v[1] - v[0])
        return [u[0] - m * v[0], m]

    def _advance(self, pose):
        if self.lastPose is not None:
            self.odometer += math.hypot(pose[0] - self.lastPose[0], pose[1] - self.lastPose[1])
        self.lastPose = pose

    def _project(self, pixels, pose):
        if len(pixels) == 0:
            return np.zeros((0, 2)), np.zeros((0, 2))
        pixels = np.asarray(pixels, dtype=float)
        x, y = self.projector.pixelToGround(pixels[:, 0], pixels[:, 1])
        ok = np.isfinite(x)
        robot = np.c_[x[ok], y[ok]]
        ox, oy = toOdom(pose, robot[:, 0], robot[:, 1])
        return robot, np.c_[ox, oy]

    def _groundWidths(self, pixels, widths):
        """vegetation width (m on the ground) of each point kept by _project, from its width in pixels"""
        pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
        w = np.asarray(widths, dtype=float)
        ok = np.isfinite(self.projector.pixelToGround(pixels[:, 0], pixels[:, 1])[0])
        xl, yl = self.projector.pixelToGround(pixels[ok, 0] - w[ok] / 2, pixels[ok, 1])
        xr, yr = self.projector.pixelToGround(pixels[ok, 0] + w[ok] / 2, pixels[ok, 1])
        return np.nan_to_num(np.clip(np.hypot(xr - xl, yr - yl), 0.01, 0.3), nan=0.01)

    def _fitRow(self, pts, pose):
        """robot-frame curve (a, b, c) of a row, y = a + b*x + c*x^2"""
        x, y = toRobot(pose, pts[:, 0], pts[:, 1])
        return fitCurve(x, y, np.minimum(pts[:, 2], self.p['maxPointWeight']), self.p.get('maxCurvature', 0.2))

    def _expectedLines(self, pose, xRef, xMid=None):
        """robot-frame curves (a, b, c) where each row is looked for: its own fit while it
        stays at its offset from the lane center (at xRef and in the middle of the view,
        xMid: a row with few plants can be right at the bottom and bend away further on),
        else that place on the lane"""
        ca, cb = self._predictCenter(pose, xRef)
        cc = self.curvature
        tol = self.p.get('rowConsistency', 0.35) * self.furrowWidth
        lines = []
        self.ownFit = []            # per row: True when its line is its own fit, not its lane place
        for k in range(len(self.rows)):
            # lane center y = ca + cb*(x - xRef) + cc*(x - xRef)^2, shifted by the row offset
            lane = (ca + self.offsets[k] - cb * xRef + cc * xRef ** 2, cb - 2 * cc * xRef, cc)
            own = False
            if len(self.rows[k]) >= self.p['minPoints']:
                f = self._fitRow(self.rows[k], pose)
                if all(abs(curveAt(f, x) - curveAt(lane, x)) <= tol for x in (xRef, xMid or xRef)):
                    lane, own = f, True
            lines.append(lane)
            self.ownFit.append(own)
        return lines

    def _keepNear(self, row, line, pose, gate):
        """forget the plants of a row that are off its expected line (another row, weeds)"""
        if len(row) == 0:
            return row
        x, y = toRobot(pose, row[:, 0], row[:, 1])
        return row[np.abs(y - curveAt(line, x)) <= max(gate, 0.4 * self.furrowWidth)]

    # ------------------------------------------------------------------ initialization
    def initialize(self, pixels, pose, xRef, widths=None):
        """find the rows on the ground from all plant points (u, v) of one image:
        orientation that lines the plants up best, row spacing from the periodicity of the
        lateral histogram, one row per peak, then the evenly spaced rows around the robot.
        widths: vegetation width (pixels) at each point, wide rows outweigh small weeds.
        True once the same lane was found in initConfirmFrames images in a row."""
        recovering = self.lane is not None
        if not self._findLane(pixels, pose, xRef, widths):
            if self.lane is None or self._laneRows() <= 0:
                self._countOffLane(recovering)
                self.candidates = []
                return False
            # the rows do not fit the lane followed before (its position comes from the
            # odometry, extrapolated over the recovery): a whole lane of laneRows rows around
            # the robot (it is still within half a furrow of its center) is the same one.
            # laneConflict (see _matchLane): the lane followed had slid before the loss (the robot,
            # slower to turn, is still on the right lane), or a weed strip is taken for a row: the
            # robot tells, the lane around it is taken only when the robot is well inside it
            maxOffset = 1.0 / 3 if self.laneConflict is not None else None
            memory, reason = self.lane, self.status
            self.lane = None
            if not self._findLane(pixels, pose, xRef, widths, maxOffset):
                self._countOffLane(recovering)
                self.lane, self.status = memory, reason
                self.candidates = []
                return False
        self.offLaneFrames = 0
        # confirmation: same rows (odom), same furrow, in consecutive images
        lane = (self.centerOdom, len(self.rows), self.furrowWidth)
        if self.candidates:
            (ox, oy, direction), n, furrow = self.candidates[-1]
            # previous candidate center seen from the current pose, at xRef
            x, y = toRobot(pose, ox, oy)
            previous = y + math.tan(direction - pose[2]) * (xRef - x)
            if not (n == lane[1] and abs(furrow - lane[2]) <= 0.1 * furrow
                    and abs(previous - self.center[0]) <= self.p['maxLateralJump']):
                self.candidates = []
        self.candidates.append(lane)
        need = self.p.get('initConfirmFrames', 1)
        if len(self.candidates) < need:
            self.initialized = False
            self.status = 'init: lane found %d/%d times' % (len(self.candidates), need)
            return False
        self.candidates = []
        if self.lane is None and not self.laneRowsFound:
            # laneRows 0: the rows of the lane confirmed at the start of the row, for the recovery
            # (not those of a single image: one can miss a row)
            self.laneRowsFound = len(self.offsets)
            # and its edges: the wheel paths seen empty then must stay so (see _edgeRow)
            self.laneEdges = self.edgeInit
        self.initialized = True
        return True

    def _findLane(self, pixels, pose, xRef, widths, maxOffset=None):
        """maxOffset: stricter limit of the robot offset from the lane center, in furrows (the
        default is the tracking one, maxLateralError)"""
        self.reset()
        self._advance(pose)
        pixels = np.asarray(pixels, dtype=float).reshape(-1, 2)
        robot, odom = self._project(pixels, pose)
        if len(robot) < self.p['minRows'] * self.p['minPoints']:
            return self._fail('%d plants on the ground' % len(robot))
        weight = np.ones(len(robot))
        if widths is not None and len(widths) == len(pixels):
            # ground width of each vegetation run: a weed is a few cm, a crop row much wider
            w = np.asarray(widths, dtype=float)
            ok = np.isfinite(self.projector.pixelToGround(pixels[:, 0], pixels[:, 1])[0])
            xl, yl = self.projector.pixelToGround(pixels[ok, 0] - w[ok] / 2, pixels[ok, 1])
            xr, yr = self.projector.pixelToGround(pixels[ok, 0] + w[ok] / 2, pixels[ok, 1])
            weight = np.nan_to_num(np.clip(np.hypot(xr - xl, yr - yl), 0.01, 0.3), nan=0.01)

        binSize = 0.02
        kernel = np.exp(-0.5 * (np.arange(-4, 5) / 1.5) ** 2)
        best = None
        for heading in np.radians(np.arange(-self.p['maxHeadingError'], self.p['maxHeadingError'] + 0.5, 1.0)):
            lat = robot[:, 1] - math.tan(heading) * (robot[:, 0] - xRef)
            lo = np.floor(lat.min() / binSize) * binSize - 5 * binSize
            hist, edges = np.histogram(lat, bins=np.arange(lo, lat.max() + 6 * binSize, binSize), weights=weight)
            hist = np.convolve(hist, kernel, mode='same')
            score = np.sum(hist ** 2)
            if best is None or score > best[0]:
                best = (score, heading, hist, edges)
        _, heading, hist, edges = best
        lat = robot[:, 1] - math.tan(heading) * (robot[:, 0] - xRef)
        centers = (edges[:-1] + edges[1:]) / 2

        # furrow: given, or the period of the lateral histogram (autocorrelation), which
        # does not depend on a leaf cluster giving two close peaks
        if self.p['furrowWidth'] > 0:
            furrow, ref = self.p['furrowWidth'], 'furrow_width parameter'
        else:
            h0 = hist - hist.mean()
            ac = np.correlate(h0, h0, mode='full')[len(h0) - 1:]
            lags = np.arange(len(ac)) * binSize
            band = (lags >= self.p['minFurrowWidth']) & (lags <= self.p.get('maxFurrowWidth', 1.2))
            if not band.any() or ac[band].max() <= 0:
                if self.p['minRows'] > 1:
                    return self._fail('no periodic rows')
                return self._fail('set furrow_width when following a single row')
            i = np.flatnonzero(band)[np.argmax(ac[band])]
            # the furrow is the period of the rows, the fundamental: the rows of a bed also line
            # up at 2, 3, 4 furrows (and the bed pitch), and one of these can correlate best.
            # The smallest sub-multiple of the best lag that still correlates well is the furrow
            for d in (4, 3, 2):
                j0 = int(round(i / d))
                if j0 * binSize < self.p['minFurrowWidth']:
                    continue
                lo_, hi_ = max(j0 - 2, 1), min(j0 + 3, len(ac) - 1)
                j = lo_ + int(np.argmax(ac[lo_:hi_]))
                if ac[j] >= 0.5 * ac[i] and ac[j] >= ac[j - 1] and ac[j] >= ac[j + 1]:
                    i = j
                    break
            # parabolic refinement of the period
            if 0 < i < len(ac) - 1 and (ac[i - 1] - 2 * ac[i] + ac[i + 1]) != 0:
                i = i + 0.5 * (ac[i - 1] - ac[i + 1]) / (ac[i - 1] - 2 * ac[i] + ac[i + 1])
            furrow, ref = float(i * binSize), 'measured furrow'
        if furrow < self.p['minFurrowWidth']:
            return self._fail('furrow %.2f m < %.2f m' % (furrow, self.p['minFurrowWidth']))

        # peaks: local maxima with enough plants, strongest first, at least 0.6 furrow apart
        peaks = []
        for i in np.argsort(-hist):
            if hist[i] <= 0 or (i > 0 and hist[i - 1] > hist[i]) or (i + 1 < len(hist) and hist[i + 1] > hist[i]):
                continue
            if any(abs(centers[i] - q) < 0.6 * furrow for q in peaks):
                continue
            if np.count_nonzero(np.abs(lat - centers[i]) < 0.25 * furrow) >= self.p['minPoints'] \
                    and hist[i] >= 0.25 * hist.max():
                peaks.append(centers[i])
        peaks = sorted(peaks)
        if len(peaks) < self.p['minRows']:
            return self._fail('%d row(s) found, %d needed' % (len(peaks), self.p['minRows']))

        # rows of one bed: chain of neighbouring rows around the robot, up to the wheel paths.
        # Rows of a bed are about one furrow apart (wavy rows: +-30 %), a wheel path is wider
        # (1.7 furrow and more): two peaks belong to the same bed 0.7 to 1.45 furrow apart. A
        # closer peak along the bed edge is a weed strip, not one more row of the bed
        bedGap = self.p.get('bedGap', 1.45) * furrow
        minGap = 0.7 * furrow
        k0 = int(np.argmin(np.abs(np.array(peaks) - self.p['targetOffset'])))
        lo = hi = k0
        while lo > 0 and minGap <= peaks[lo] - peaks[lo - 1] <= bedGap:
            lo -= 1
        while hi + 1 < len(peaks) and minGap <= peaks[hi + 1] - peaks[hi] <= bedGap:
            hi += 1
        chain = peaks[lo:hi + 1]
        if len(chain) < self.p['minRows']:
            return self._fail('row spacing %s m does not match the %s %.2f m'
                              % (np.round(np.diff(peaks), 2).tolist(), ref, furrow))
        laneRows = self._laneRows()
        if laneRows > 0 and self.lane is None:
            # the lane is made of laneRows rows: the ones around the robot's target
            if len(chain) < laneRows:
                return self._fail('%d row(s) of the %d of the lane visible' % (len(chain), laneRows))
            starts = range(len(chain) - laneRows + 1)
            k = min(starts, key=lambda j: abs(np.mean(chain[j:j + laneRows]) - self.p['targetOffset']))
            chain = chain[k:k + laneRows]
        if self.lane is None:
            self.edgeInit = self._emptyEdges(robot[:, 0], lat, chain, furrow, heading, xRef)

        # each row: its plants, line fitted on them
        gate = min(0.4 * furrow, max(self.p['gateRatio'] * furrow, self.p['minGate']))
        fits, rows, nearX = [], [], []
        for c in chain:
            near = np.abs(lat - c) <= gate
            if np.count_nonzero(near) < self.p['minPoints']:
                return self._fail('row at %+.2f m has too few plants' % c)
            fits.append(fitCurve(robot[near, 0], robot[near, 1], weight[near], self.p.get('maxCurvature', 0.2)))
            nearX.append(float(np.min(robot[near, 0])))
            rows.append(np.c_[odom[near], np.ones(np.count_nonzero(near)),
                              np.full(np.count_nonzero(near), self.odometer)])
        # rows compared where their plants are seen: at xRef (bottom of the image, maybe hidden
        # by a tool) the curves are extrapolated, wrong by several cm on wavy rows
        xMid = float(np.median(robot[:, 0]))
        lat0 = np.array([curveAt(f, xMid) for f in fits])
        if self.lane is not None:
            # same row as before the loss: place the rows found into the known lane
            match = self._matchLane(lat0, pose, xMid)
            if match is None and self.laneConflict is not None:
                return self._fail('the whole lane is seen %.0f cm from the lane followed, part of it fits one '
                                  'row over: not sure which rows are the lane' % (100 * self.laneConflict))
            if match is None:
                return self._fail('rows found do not match the lane followed before')
            keep, offsets, furrow = match
            fits = [fits[j] for j in keep]
            rows = [rows[j] for j in keep]
            nearX = [nearX[j] for j in keep]
            lat0 = lat0[keep]
        headings = np.degrees(np.arctan([f[1] + 2 * f[2] * xMid for f in fits]))
        if np.max(np.abs(headings - np.median(headings))) > self.p['maxRowAngleSpread']:
            return self._fail('rows not parallel (%s deg)' % np.round(headings, 1).tolist())
        if self.lane is None:
            offsets = list(lat0 - np.mean(lat0))
        # lane center at xRef: y = center + slope*(x - xRef) + bend*(x - xRef)^2
        center = float(np.mean([curveAt(f, xRef) for f in fits]) - np.mean(offsets))
        slope = float(np.mean([f[1] + 2 * f[2] * xRef for f in fits]))
        bend = float(np.mean([f[2] for f in fits]))
        # robot offset measured as tracking does (update): at the nearest plants, not extrapolated
        # under the robot, and within the same limit: a lane found with the robot further than
        # tracking allows is not taken (tracking would reject it at once, and the robot would creep
        # on in loss / recovery cycles, off the lane, wheels towards the crops)
        offset = self.robotOffset(center, slope, xRef, bend, at=min(max(min(nearX), 0.0), xRef))
        maxLateral = self.p['maxLateralError'] if self.p['maxLateralError'] > 0 else furrow / 2
        if abs(offset) > maxLateral:
            if maxOffset is None and abs(offset) <= furrow:
                # (not after a lane conflict: there the lane around the robot is itself in doubt, a few
                # steps forward can settle it; nor a "lane" more than a furrow away: rows of two beds
                # taken for one lane, not the robot off its lane)
                self.offLane = offset
            return self._fail('robot %.0f cm from the lane center, more than %.0f cm: the wheels would '
                              'go onto the crop rows' % (100 * offset, 100 * maxLateral))
        if maxOffset is not None and abs(offset) > maxOffset * furrow:
            return self._fail('robot %.2f m from the lane center, more than %.2f m' % (offset, maxOffset * furrow))

        offsets = list(offsets)
        if self.lane is not None:
            # the rows of the lane not found again are tracked too, from their place in the lane
            # (empty until their plants are seen): the whole lane checks the consistency
            for o in self.lane[0]:
                if all(abs(o - q) > 1e-6 for q in offsets):
                    rows.append(np.zeros((0, 4)))
                    offsets.append(o)
            order = np.argsort(offsets)
            rows, offsets = [rows[j] for j in order], [offsets[j] for j in order]
        self.furrowWidth = furrow
        self.rows = rows
        self.offsets = list(offsets)
        self.laneOffsets = list(self.lane[0]) if self.lane is not None else list(offsets)
        self._setCenter(center, slope, pose, xRef)
        self.curvature = bend
        self.badFrames = 0
        self.status = 'tracking %d rows, furrow %.2f m (%s)' % (len(rows), furrow,
                                                              'set' if self.p['furrowWidth'] > 0 else 'measured')
        return True

    def _countOffLane(self, recovering):
        # only after a loss: at the start of a row the robot was just placed on its lane, a lane found
        # away from it is a wrong guess (weeds, merged beds), not the robot off its lane
        self.offLaneFrames = self.offLaneFrames + 1 if self.offLane is not None and recovering else 0

    def robotOffLane(self):
        """the lane was found in initConfirmFrames images in a row, but the robot is further from its
        center than tracking allows: driving on (recovery steps) would take the wheels onto the
        crop rows, the robot must stop"""
        return self.offLaneFrames >= max(self.p.get('initConfirmFrames', 1), 1)

    def _laneRows(self):
        """rows of one lane: the laneRows parameter, else as many as found at the start of the row"""
        return self.p.get('laneRows', 0) or getattr(self, 'laneRowsFound', 0)

    def _matchLane(self, lat, pose, xAt):
        """rows found (lateral at xAt, sorted) -> (indices kept, their lane offsets, furrow),
        aligned on the known lane so that the center is the closest to the previous one"""
        laneOffsets, furrow, centerOdom = self.lane
        self.centerOdom = centerOdom
        predicted = self._predictCenter(pose, xAt)[0]
        pattern = np.array(laneOffsets)
        best = whole = None
        for shift in range(-len(lat) + 1, len(pattern)):
            pairs = [(j, j + shift) for j in range(len(lat)) if 0 <= j + shift < len(pattern)]
            if len(pairs) < self.p['minRows']:
                continue
            center = np.mean([lat[j] - pattern[i] for j, i in pairs])
            err = abs(center - predicted)
            if len(pairs) == len(pattern) and (whole is None or err < whole):
                whole = err
            if err > furrow / 2:
                continue
            # as many rows of the lane as possible, then the center closest to the prediction
            # (a 2-row match shifted by one row can be closer to a drifted prediction)
            if best is None or len(pairs) > len(best[1]) or (len(pairs) == len(best[1]) and err < best[0]):
                best = (err, pairs)
        if best is None:
            return None
        if len(best[1]) < len(pattern) and whole is not None and whole > furrow / 2:
            # as many peaks as the lane has rows, but not where the lane was followed, while part
            # of the lane fits there: either the lane had slid before the loss (bend, weeds) and the
            # prediction is one row off, or a weed strip along the bed edge is taken for a row and
            # a row of the lane is missed. The rows cannot tell which: no match, initialize takes the
            # whole lane around the robot only if the robot is well inside it, else the robot stops
            self.laneConflict = whole
            return None
        return [j for j, _ in best[1]], [pattern[i] for _, i in best[1]], furrow

    def _fail(self, reason):
        self.initialized = False
        self.status = 'init failed: ' + reason
        return False

    # ------------------------------------------------------------------ tracking
    def update(self, rowPixels, pose, xRef, xNear, xAhead=None, exiting=False, rowWidths=None, allPixels=None):
        """returns True while the lane is tracked; self.status tells why not.
        xAhead: plants of the rows beyond it count as 'row continues' (row end detection).
        exiting: past the last plants, keep the lane from the history / odometry, never lost.
        rowWidths: vegetation width (pixels) of each point of rowPixels, if known.
        allPixels: all plants (u, v) of the tracked view, also those off the rows: lane edge check"""
        odometerBefore = self.odometer
        self._advance(pose)
        gate = max(self.p['gateRatio'] * self.furrowWidth, self.p['minGate'])
        lines = self._expectedLines(pose, xRef)
        ahead = 0
        robots, odoms, widths = [], [], []
        withWidths = rowWidths is not None and all(w is not None for w in rowWidths)
        for k, pixels in enumerate(rowPixels):
            robot, odom = self._project(pixels, pose)
            robots.append(robot)
            odoms.append(odom)
            if withWidths:
                widths.append(self._groundWidths(pixels, rowWidths[k]) if len(pixels) else np.zeros(0))
            if xAhead is not None:
                # plants assigned to this row in the image, before the gate: the row goes on
                ahead += int(np.count_nonzero(robot[:, 0] > xAhead))
        robot, odom = np.vstack(robots), np.vstack(odoms)
        # plants far from the row line belong to a neighbour row or are weeds. The gate
        # widens with the distance: a small heading error of the line moves it by several
        # cm 6 m ahead, the far plants must still be accepted (or the line gets fitted on
        # the near plants only, its heading gets worse, and so on)
        gateAt = np.minimum(gate + np.maximum(robot[:, 0] - xNear, 0.0) * math.tan(math.radians(2.0)),
                            max(gate, 0.45 * self.furrowWidth))
        owner, near, dist = self._assign(robot, lines, gateAt, pose, xNear)
        candidates = [odom[near & (owner == k)] for k in range(len(self.rows))]
        if withWidths:
            # only the plants close to their row line: weeds at the edge of the gate do not count
            self._updateCropSupport(np.concatenate(widths), near & (dist <= 0.5 * gateAt), owner,
                                    self.odometer - odometerBefore)
        # farthest row plant of this image (odom), seen from here: the closer, the more accurate
        self.farthestOdom = None
        if np.any(near):
            i = int(np.argmax(np.where(near, robot[:, 0], -np.inf)))
            self.farthestOdom = odom[i]
        seen = sum(len(c) for c in candidates)
        self.noPlantSeen = 0 if seen >= self.p.get('minPointsAhead', 2) else self.noPlantSeen + 1
        if ahead >= self.p.get('minPointsAhead', 2):
            self.noPlantAhead, self.plantAhead = 0, self.plantAhead + 1
            self.lastAheadOdometer = self.odometer
        else:
            self.noPlantAhead, self.plantAhead = self.noPlantAhead + 1, 0

        newRows = [self._merge(self.rows[k], candidates[k]) for k in range(len(self.rows))]
        newRows = [self._prune(r, pose, xNear) for r in newRows]
        if len(self.boxWeeds):
            newRows = self._boxClean(newRows)
        valid = [k for k, r in enumerate(newRows)
                 if len(r) >= self.p['minPoints']
                 and self.odometer - np.max(r[:, 3]) <= self.p['maxRowGap']]
        # rows with enough plants seen in the last 0.5 m (not only old ones about to be pruned)
        self.freshRows = sum(1 for r in newRows
                             if np.count_nonzero(r[:, 3] >= self.odometer - 0.5) >= self.p['minPoints'])
        if len(valid) < self.p['minRows']:
            self.rows = newRows
            if exiting:
                return self._deadReckoning(pose, xRef, '%d row(s) left' % len(valid))
            self.status = 'lost: %d row(s) visible, %d needed' % (len(valid), self.p['minRows'])
            return False

        xMid = xAhead if xAhead is not None else xRef
        tol = self.p.get('rowConsistency', 0.35) * self.furrowWidth
        fits = [self._fitRow(newRows[k], pose) for k in valid]
        # lane center from each visible row, shifted by its offset measured at initialization.
        # The rows of a bed keep their spacing: a row whose center disagrees with the others
        # (or, with 2 rows, with the previous center) by more than rowConsistency furrow has
        # drifted onto a neighbour row or weeds: not used, its plants off its place forgotten
        centers = np.array([curveAt(f, xRef) - self.offsets[k] for f, k in zip(fits, valid)])
        ref = float(np.median(centers)) if len(centers) >= 3 else self._predictCenter(pose, xRef)[0]
        # same in the middle of the view: a row partly hidden can be right at xRef and bend
        # away further on (badly constrained curve)
        centersAhead = np.array([curveAt(f, xMid) - self.offsets[k] for f, k in zip(fits, valid)])
        if len(centersAhead) >= 3:
            refAhead = float(np.median(centersAhead))
        else:
            pa, pb = self._predictCenter(pose, xRef)
            refAhead = pa + pb * (xMid - xRef) + self.curvature * (xMid - xRef) ** 2
        dev = np.maximum(np.abs(centers - ref), np.abs(centersAhead - refAhead))
        # full weight up to tol/2, none at tol: a wavy row moving around the limit does not
        # make the lane center jump from one image to the next
        weight = np.clip(2.0 - 2.0 * dev / tol, 0.0, 1.0)
        consistent = weight > 0
        for j in np.flatnonzero(~consistent):
            newRows[valid[j]] = self._keepNear(newRows[valid[j]], lines[valid[j]], pose, gate)
        # the lane holds while most of its well seen rows agree: in a sharp bend two rows of four
        # can drift together onto their neighbours, and two against two tells nothing. A row seen
        # again after a gap (a few plants, its fit not settled yet) does not vote, and with fewer
        # than 3 such rows each row is checked against the lane followed: min_rows of them do
        strong = np.array([len(newRows[k]) >= 2 * self.p['minPoints'] for k in valid])
        enough = np.count_nonzero(consistent) >= self.p['minRows']
        if np.count_nonzero(strong) >= 3:
            enough = enough and np.count_nonzero(consistent & strong) >= np.count_nonzero(strong) // 2 + 1
        if not enough:
            reason = 'rows not evenly spaced (%s cm from the lane)' % np.round(100 * dev).astype(int).tolist()
            if exiting:
                self.rows = newRows
                return self._deadReckoning(pose, xRef, reason)
            self.badFrames += 1
            self.rows = [self._keepNear(r, l, pose, gate) for r, l in zip(newRows, lines)]
            self.center = self._predictCenter(pose, xRef)
            self.status = 'rejected (%d/%d): %s' % (self.badFrames, self.p['maxBadFrames'], reason)
            if self.badFrames > self.p['maxBadFrames']:
                self.status = 'lost: ' + reason
                return False
            return True
        w = weight[consistent]
        fits = [f for f, c in zip(fits, consistent) if c]
        valid = [k for k, c in zip(valid, consistent) if c]
        a = float(np.average(centers[consistent], weights=w))
        # slope and bend at xRef: y = a + b*(x - xRef) + c*(x - xRef)^2
        b = float(np.average([f[1] + 2 * f[2] * xRef for f in fits], weights=w))
        c = float(np.average([f[2] for f in fits], weights=w))
        lateral, heading = a, math.degrees(math.atan(b))
        # robot offset from where the controller drives it (camera above the lane center),
        # at the robot (x = 0): independent of the heading, unlike the value at xRef
        # (at the robot when the history reaches it, else at the nearest plants: the curves
        # extrapolated behind their plants are not reliable)
        xs = min(float(np.min(toRobot(pose, newRows[k][:, 0], newRows[k][:, 1])[0])) for k in valid)
        offset = self.robotOffset(a, b, xRef, c, at=min(max(xs, 0.0), xRef))

        # the field does not move: compare with the previous estimate carried over in odom,
        # so that the robot turning (which moves the point at xRef) is not taken for a jump
        predicted = self._predictCenter(pose, xRef)
        # measured where the rows are seen (the bottom of the image can be hidden, e.g. by a
        # tool: there the lane is extrapolated and moves when the fit changes)
        dx = (xAhead if xAhead is not None else xRef) - xRef
        before = predicted[0] + predicted[1] * dx + self.curvature * dx ** 2
        now = lateral + b * dx + c * dx ** 2
        reason = None
        if abs(now - before) > self.p['maxLateralJump']:
            reason = 'lateral jump %.0f cm -> %.0f cm' % (100 * before, 100 * now)
        elif abs(offset) > self.maxLateralError():
            reason = 'lateral error %.0f cm > %.0f cm' % (100 * offset, 100 * self.maxLateralError())
        elif abs(heading) > self.p['maxHeadingError']:
            reason = 'heading error %.1f deg > %.1f deg' % (heading, self.p['maxHeadingError'])
        else:
            reason = self._weakRow()
        if reason is None and not exiting:
            # a crop row past a lane edge: lost once seen in more than maxBadFrames images (others too
            # sparse to tell in between). One image alone changes nothing (a weed patch at the edge)
            edge = self._edgeRow(allPixels, pose, lateral, b, c, xRef, xNear)
            if edge is not None and self.edgeFrames > self.p['maxBadFrames']:
                self.status = 'lost: ' + edge
                return False
        if reason is not None and exiting:
            self.rows = newRows
            return self._deadReckoning(pose, xRef, reason)
        if reason is not None:
            # implausible: keep the history as it was, so one bad image cannot pull the lines
            self.badFrames += 1
            self.center = predicted
            self.status = 'rejected (%d/%d): %s' % (self.badFrames, self.p['maxBadFrames'], reason)
            if self.badFrames > self.p['maxBadFrames']:
                self.status = 'lost: ' + reason
                return False
            return True

        self.rows = newRows
        self.badFrames = 0
        self._setCenter(lateral, b, pose, xRef)
        self.curvature = c
        self.status = 'tracking %d/%d rows, lateral %+.0f cm, heading %+.1f deg' % (
            len(valid), len(self.rows), 100 * offset, heading)
        return True

    def _assign(self, robot, lines, gateAt, pose, xNear):
        """each plant of the image to one row (owner) if within the gate of its line (near).
        Each plant goes to the closest row only: two rows can never share plants, so a row
        cannot slide onto its neighbour. The rows are grown from the robot outwards, half a
        metre at a time (growStep), refitted on the plants accepted so far: in a bend the far
        plants leave the row extrapolated over 3 m, but not the one extrapolated over 0.5 m
        (1 m steps let the rows of a sharp bend take the plants of their neighbour, all of them
        together, which no spacing check can see).
        A row on its lane place (its own fit had drifted, see _expectedLines) is grown from the
        plants of this image only, and only while it stays at that place: its history is the
        drifted one."""
        owner = np.zeros(len(robot), dtype=int)
        near = np.zeros(len(robot), dtype=bool)
        distance = np.full(len(robot), np.inf)
        if not len(robot):
            return owner, near, distance
        ownFit = getattr(self, 'ownFit', [True] * len(lines))
        tol = self.p.get('rowConsistency', 0.35) * self.furrowWidth
        hist = []
        for r in self.rows:
            if len(r):
                hx, hy = toRobot(pose, r[:, 0], r[:, 1])
                hist.append((hx, hy, np.minimum(r[:, 2], self.p['maxPointWeight'])))
            else:
                hist.append((np.zeros(0), np.zeros(0), np.zeros(0)))
        cur = list(lines)
        step = self.p.get('growStep', 0.5)
        fronts = np.arange(xNear + step, robot[:, 0].max() + step, step) if step > 0 else [np.inf]
        done = np.zeros(len(robot), dtype=bool)
        for k, front in enumerate(fronts):
            last = k == len(fronts) - 1
            win = ~done & ((robot[:, 0] <= front) | last)
            if not np.any(win):
                continue
            idx = np.flatnonzero(win)
            dist = np.abs(robot[idx, 1][None, :] - np.array([curveAt(f, robot[idx, 0]) for f in cur]))
            own = np.argmin(dist, axis=0)
            ok = dist[own, np.arange(len(idx))] <= gateAt[idx]
            owner[idx], near[idx], done[idx] = own, ok, True
            distance[idx] = dist[own, np.arange(len(idx))]
            if last:
                break
            # refit the rows on their history and the plants accepted so far
            for j in range(len(cur)):
                mine = near & (owner == j)
                if not np.any(mine):
                    continue
                hx, hy, hw = hist[j]
                behind = hx <= front        # older plants further ahead were gated on the old curve
                if not ownFit[j]:
                    behind = np.zeros(len(hx), dtype=bool)
                x = np.r_[hx[behind], robot[mine, 0]]
                if len(x) < self.p['minPoints']:
                    continue
                f = fitCurve(x, np.r_[hy[behind], robot[mine, 1]],
                             np.r_[hw[behind], np.ones(np.count_nonzero(mine))], self.p.get('maxCurvature', 0.2))
                if ownFit[j] or abs(curveAt(f, front) - curveAt(lines[j], front)) <= tol:
                    cur[j] = f
        return owner, near, distance

    def _updateCropSupport(self, widths, near, owner, step):
        """plants given to each row in this image, faded over the last metre driven"""
        if self.cropSupport is None or len(self.cropSupport) != len(self.rows):
            self.cropSupport = np.zeros((len(self.rows), 2))
            self.cropSupportStart = self.odometer
        self.cropSupport *= math.exp(-step / self.p.get('cropSupportLength', 1.0))
        for k in range(len(self.rows)):
            mine = near & (owner == k)
            self.cropSupport[k] += (float(np.sum(widths[mine])), float(np.count_nonzero(mine)))

    def _weakRow(self):
        """a row of the lane made of small plants only, while the others are wide crops: the
        lane slid onto weeds between two beds (a wheel path two furrows wide with weeds in its
        middle looks like a row of the bed). A row without any plant (a gap) is not weak."""
        ratio = self.p.get('cropWidthRatio', 0.4)
        if ratio <= 0 or self.cropSupport is None or \
                self.odometer - self.cropSupportStart < self.p.get('cropSupportLength', 1.0):
            return None
        sumW, n = self.cropSupport[:, 0], self.cropSupport[:, 1]
        # a row with few points compared to the others is a gap (missing crops, a few weeds
        # left in its line), not a weak row
        seen = (n >= 3) & (n >= 0.25 * float(np.median(n)))
        mean = np.where(seen, sumW / np.maximum(n, 1e-9), np.nan)
        if np.count_nonzero(seen) >= 3:
            ref = float(np.nanmedian(mean))
            # the crop width of this row, kept over a recovery that finds only part of the lane
            self.cropWidthRef = ref
        elif getattr(self, 'cropWidthRef', None) is not None and np.any(seen):
            ref = self.cropWidthRef
        else:
            return None
        if ref < self.p.get('minCropWidth', 0.03):
            # seedlings: crops as small as weeds, the width tells nothing
            return None
        weak = [k for k in range(len(mean)) if seen[k] and mean[k] < ratio * ref]
        if not weak:
            return None
        return 'row %s: small plants only (%.0f cm wide, rows %.0f cm): weeds, not the crop rows' % (
            ','.join(str(k + 1) for k in weak), 100 * np.nanmin(mean), 100 * ref)

    def _emptyEdges(self, x, lat, chain, furrow, heading, xRef):
        """at the start of the row: (right, left), the wheel path one furrow beyond each outer row
        of the lane is in the view and holds no crop row (less than half the plants of a lane row
        there). x, lat: the plants, along and across the lane (lat as the rows chain)"""
        rows = bandSupport(x, lat, chain, furrow, float(np.min(x)))
        seen = rows[rows[:, 0] >= self.p['minPoints']]
        if len(seen) < 2:
            return False, False
        n, cover = np.median(seen[:, 0]), np.median(seen[:, 1])
        if n < 2 * self.p['minPoints'] or cover < 3:
            return False, False
        xs = np.linspace(float(np.min(x)), float(np.max(x)), 12)
        width = 2 * self.projector.K[2] + 1
        out = []
        for o in (chain[0] - furrow, chain[-1] + furrow):
            u, _ = self.projector.groundToPixel(xs, o + math.tan(heading) * (xs - xRef))
            visible = np.mean((np.asarray(u) >= 0) & (np.asarray(u) < width)) >= 0.7
            m, c = bandSupport(x, lat, [o], furrow, float(np.min(x)))[0]
            out.append(bool(visible and min(m / n, c / cover) < 0.5))
        return tuple(out)

    def _edgeRow(self, allPixels, pose, a, b, c, xRef, xNear):
        """a crop row one furrow beyond an outer row of the lane, where the start of the row showed
        an empty wheel path: the lane slid by one row. In a bend, dense rows (onions) all move onto
        their neighbours together: they stay evenly spaced and agree, the robot follows them onto
        the crops, no other check sees it. The lane edge does: past the outer row a crop row comes in
        (and the other outer row goes into the wheel path). allPixels: all plants of the tracked view"""
        ratio = self.p.get('edgeRowRatio', 0.75)
        if allPixels is None or ratio <= 0 or not any(self.laneEdges) or len(allPixels) == 0:
            return None
        robot, _ = self._project(allPixels, pose)
        robot = robot[robot[:, 0] >= xNear]
        if len(robot) == 0:
            return None
        x = robot[:, 0]
        u = robot[:, 1] - (a + b * (x - xRef) + c * (x - xRef) ** 2)
        offs = sorted(self.laneOffsets)
        f = self.furrowWidth
        support = bandSupport(x, u, offs + [offs[0] - f, offs[-1] + f], f, xNear)
        rows = support[:-2]
        seen = rows[rows[:, 0] >= self.p['minPoints']]
        if len(seen) < 2:
            return None
        n, cover = np.median(seen[:, 0]), np.median(seen[:, 1])
        if n < 2 * self.p['minPoints'] or cover < 3:
            # too few plants in the lane rows to tell (seedlings, gaps): the images with a row past
            # the edge before are not forgotten
            return None
        for k, side in enumerate(('right', 'left')):
            m, cv = support[len(offs) + k]
            score = min(m / n, cv / cover)
            if self.laneEdges[k] and score > ratio:
                self.edgeFrames += 1
                return 'a crop row one furrow past the %s edge of the lane (%.0f %% of a lane row): the lane ' \
                       'slid by one row' % (side, 100 * score)
        self.edgeFrames = 0
        return None

    def _deadReckoning(self, pose, xRef, reason):
        """keep the last lane center line (odom): straight on with the odometry"""
        self.center = self._predictCenter(pose, xRef)
        self.status = 'exit, lane from odometry (%s)' % reason
        return True

    def rowEnd(self):
        """no row plant ahead in rowEndFrames images and over rowEndDistance metres"""
        return self.noPlantAhead >= self.p.get('rowEndFrames', 5) and \
            self.odometer - self.lastAheadOdometer >= self.p.get('rowEndDistance', 0.5)

    def blind(self):
        """no row plant in the whole view for rowEndFrames images"""
        return self.noPlantSeen >= self.p.get('rowEndFrames', 5)

    def rowContinues(self):
        """plants ahead again in rowEndFrames images and enough rows to track (after a gap)"""
        return self.plantAhead >= self.p.get('rowEndFrames', 5) and \
            getattr(self, 'freshRows', 0) >= self.p['minRows']

    def alongLane(self, x, y):
        """distance along the lane center line (odom), from its reference point"""
        ox, oy, direction = self.centerOdom
        return (x - ox) * math.cos(direction) + (y - oy) * math.sin(direction)

    def lastPlantAlong(self):
        """position along the lane of the farthest plant of the tracked rows"""
        pts = [r[:, :2] for r in self.rows if len(r)]
        if not pts:
            return None
        pts = np.vstack(pts)
        return float(np.max(self.alongLane(pts[:, 0], pts[:, 1])))

    def _setCenter(self, a, b, pose, xRef):
        self.center = (a, b)
        ox, oy = toOdom(pose, xRef, a)
        self.centerOdom = (ox, oy, pose[2] + math.atan(b))

    def _predictCenter(self, pose, xRef):
        """previous lane center line, seen from the current pose: (y at xRef, slope)"""
        ox, oy, direction = self.centerOdom
        x, y = toRobot(pose, ox, oy)
        b = math.tan(direction - pose[2])
        return y + b * (xRef - x), b

    def robotOffset(self, a, b, xRef, c=0.0, at=0.0):
        """lateral offset of the robot from its target line, lane center (a at xRef, slope b,
        bend c: y = a + b*(x - xRef) + c*(x - xRef)^2), measured at x = at"""
        d = at - xRef
        return -((a + b * d + c * d ** 2) - self.p['targetOffset'])

    def maxLateralError(self):
        if self.p['maxLateralError'] > 0:
            return self.p['maxLateralError']
        return self.furrowWidth / 2

    def rowLines(self, pose, xRef, xFar=None):
        """robot-frame lines (a at xRef, b) of all rows, and of the lane center: the chords of
        the curves between xRef and xFar (straight lines for the image), else their tangents"""
        def line(f):
            if xFar is None or xFar <= xRef:
                return curveAt(f, xRef), f[1] + 2 * f[2] * xRef
            y0, y1 = curveAt(f, xRef), curveAt(f, xFar)
            return y0, (y1 - y0) / (xFar - xRef)
        rows = [line(f) for f in self._expectedLines(pose, xRef, (xRef + xFar) / 2 if xFar else None)]
        if self.center is None:
            return rows, None
        a, b = self.center
        return rows, line((a - b * xRef + self.curvature * xRef ** 2, b - 2 * self.curvature * xRef, self.curvature))

    def addBoxPlants(self, odomXY, isCrop):
        """plants classified by the vision box (phenotyping cameras under the robot), odom frame.
        A complement of the navigation camera, not a replacement: the plants it calls weeds are
        taken out of the row histories (they pass under the box after having been seen ahead),
        so weed patches stop pulling the rows"""
        odomXY = np.asarray(odomXY, dtype=float).reshape(-1, 2)
        if not len(odomXY):
            return
        isCrop = np.asarray(isCrop, dtype=bool)
        keep = self.p.get('boxMemory', 600)
        self.boxWeeds = np.vstack([self.boxWeeds, odomXY[~isCrop]])[-keep:]
        self.boxCrops = np.vstack([self.boxCrops, odomXY[isCrop]])[-keep:]

    def boxDetections(self, pose, xy, isCrop):
        """same, plants in the robot frame (x forward, y left)"""
        xy = np.asarray(xy, dtype=float).reshape(-1, 2)
        if len(xy):
            ox, oy = toOdom(pose, xy[:, 0], xy[:, 1])
            self.addBoxPlants(np.c_[ox, oy], isCrop)

    def _boxClean(self, rows):
        """row histories without the plants the vision box saw as weeds (and not as crops: a crop
        detection closer wins, the box can be wrong)"""
        r0 = self.p.get('boxRadius', 0.04)
        out = []
        for r in rows:
            if len(r):
                dw = np.min(np.hypot(r[:, 0:1] - self.boxWeeds[None, :, 0], r[:, 1:2] - self.boxWeeds[None, :, 1]), axis=1)
                dc = (np.min(np.hypot(r[:, 0:1] - self.boxCrops[None, :, 0], r[:, 1:2] - self.boxCrops[None, :, 1]), axis=1)
                      if len(self.boxCrops) else np.full(len(r), np.inf))
                r = r[~((dw < r0) & (dw < dc))]
            out.append(r)
        return out

    def _merge(self, row, odom):
        """add plant centers; one seen again (within merge radius) is averaged, not duplicated"""
        row = row.copy()
        r2 = self.p['mergeRadius'] ** 2
        for pt in odom:
            if len(row):
                d2 = np.sum((row[:, :2] - pt) ** 2, axis=1)
                i = int(np.argmin(d2))
                if d2[i] <= r2:
                    w = row[i, 2]
                    row[i, :2] = (row[i, :2] * w + pt) / (w + 1)
                    row[i, 2] = w + 1
                    row[i, 3] = self.odometer
                    continue
            row = np.vstack([row, [pt[0], pt[1], 1.0, self.odometer]])
        return row

    def _prune(self, row, pose, xNear):
        """keep the last historySize plants, at most historyLength metres behind the view"""
        if len(row) == 0:
            return row
        x, _ = toRobot(pose, row[:, 0], row[:, 1])
        row = row[x >= xNear - self.p['historyLength']]
        if len(row) > self.p['historySize']:
            row = row[np.argsort(row[:, 3], kind='stable')[-self.p['historySize']:]]
        return row
