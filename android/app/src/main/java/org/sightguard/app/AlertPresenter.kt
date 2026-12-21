package org.sightguard.app

import org.sightguard.app.core.*

data class PresentationConfig(val cooldownMs: Long = 3000, val expiryMs: Long = 2000, val sameGeometryMemoryMs: Long = 10000, val directionMargin: Double = .05)
data class PresentedAlert(val alert: AlertEvent, val text: String, val important: Boolean, val merged: List<AlertEvent> = emptyList(), val direction: Direction? = null)

/** Mobile delivery policy is deliberately separate from the PC-compatible scheduler. */
class AlertPresenter(private val config: PresentationConfig = PresentationConfig()) {
    private data class Spoken(val eventId: String, val classId: Int, val direction: Direction, val box: List<Double>, val sourceTimeMs: Double)
    private val directions = mutableMapOf<String, Direction>()
    private val spoken = mutableListOf<Spoken>()
    private var lastOrdinaryAt: Long? = null
    fun reset() { directions.clear(); spoken.clear(); lastOrdinaryAt = null }
    fun direction(id: String, center: Double): Direction {
        return resolveDirection(directions[id], center).also { directions[id] = it }
    }

    private fun resolveDirection(previous: Direction?, center: Double): Direction =
        when (previous) {
            Direction.LEFT -> if (center <= .38 + config.directionMargin) Direction.LEFT else if (center >= .62 + config.directionMargin) Direction.RIGHT else Direction.CENTER
            Direction.RIGHT -> if (center >= .62 - config.directionMargin) Direction.RIGHT else if (center <= .38 - config.directionMargin) Direction.LEFT else Direction.CENTER
            Direction.CENTER -> if (center < .38 - config.directionMargin) Direction.LEFT else if (center > .62 + config.directionMargin) Direction.RIGHT else Direction.CENTER
            null -> if (center < .38) Direction.LEFT else if (center > .62) Direction.RIGHT else Direction.CENTER
        }

    /** Validate every member without changing the direction memory used for new proposals. */
    fun stillSupported(proposal: PresentedAlert, original: RiskFrame, latest: RiskFrame,
                       playing: Boolean = false, sceneChanged: Boolean = false): Boolean {
        if (original.streamId != latest.streamId) return false
        if (proposal.alert.alertType == "perception_limited") {
            return latest.perception.eventId == proposal.alert.eventId && latest.perception.state == EventState.ACTIVE
        }
        return (proposal.merged + proposal.alert).all { alert ->
            val event = latest.events.firstOrNull { it.eventId == alert.eventId } ?: return@all false
            if (!event.confirmed || event.classId != original.events.firstOrNull { it.eventId == alert.eventId }?.classId)
                return@all false
            // A brief tracking dropout alone is not a scene cut. Never start or retry from lost evidence.
            if (playing && !sceneChanged && !event.observedNow && event.state == EventState.LOST)
                return@all latest.timestampMs - event.lastSeenMs in 0.0..150.0
            val spatial = latest.observations.firstOrNull { it.eventId == alert.eventId }?.features?.spatial ?: return@all false
            // A presence sentence remains true on a HIGH -> MEDIUM transition.
            // Escalations and unstarted alerts must still match their original assessment.
            val level = event.assessment?.level
            val levelMatches = level == alert.riskLevel ||
                (playing && alert.alertType == "first" && alert.riskLevel == RiskLevel.HIGH && level == RiskLevel.MEDIUM)
            event.observedNow && event.state == EventState.ACTIVE &&
                levelMatches &&
                resolveDirection(proposal.direction, spatial.centerXY[0]) == proposal.direction
        }
    }
    fun choose(result: StepResult, nowMs: Long): PresentedAlert? {
        directions.keys.retainAll(result.frame.events.map { it.eventId }.toSet())
        spoken.removeAll { result.frame.timestampMs - it.sourceTimeMs > config.sameGeometryMemoryMs }
        return result.alerts.sortedByDescending { it.riskLevel?.rank ?: -1 }.firstNotNullOfOrNull { chooseCandidate(it, result, nowMs) }
    }
    // The core preserves event identity across brief occlusions and track ID changes.
    // A similar box from another event cannot suppress a confirmed HIGH risk.
    private fun alreadySpoken(event: EventSnapshot, dir: Direction, box: List<Double>) = spoken.any {
        (event.assessment?.level != RiskLevel.HIGH || it.eventId == event.eventId) &&
            it.classId == event.classId && it.direction == dir && bboxIou(it.box, box) >= .55
    }
    private fun chooseCandidate(selected: AlertEvent, result: StepResult, nowMs: Long): PresentedAlert? {
        val live = result.frame.events.filter { it.observedNow }.associateBy { it.eventId }
        if (selected.alertType == "perception_limited") return PresentedAlert(selected, "感知暂时受限", true)
        val event = live[selected.eventId] ?: return null
        if (event.assessment?.level == RiskLevel.LOW) return null
        val box = event.assessment?.let { result.frame.observations.firstOrNull { o -> o.eventId == event.eventId }?.features?.spatial?.bboxNormalized } ?: return null
        val dir = direction(event.eventId, (box[0] + box[2]) / 2)
        val prefix = when (dir) { Direction.LEFT -> "左侧"; Direction.CENTER -> "前方"; Direction.RIGHT -> "右侧" }
        val upgrade = selected.alertType == "escalation"
        if (!upgrade && alreadySpoken(event, dir, box)) return null
        val important = upgrade || event.assessment?.level == RiskLevel.HIGH
        if (!important && lastOrdinaryAt?.let { nowMs - it < config.cooldownMs } == true) return null
        val peers = result.frame.events.filter { it.observedNow && it.state == EventState.ACTIVE && it.classId == event.classId && it.assessment!!.level.rank >= RiskLevel.MEDIUM.rank }
            .filter { other ->
                val geo = result.frame.observations.firstOrNull { it.eventId == other.eventId }?.features?.spatial ?: return@filter false
                direction(other.eventId, geo.centerXY[0]) == dir && !alreadySpoken(other, dir, geo.bboxNormalized)
            }
        // Merge only currently eligible first notifications, never an unconfirmed box.
        val eligiblePeers = if (selected.alertType == "first") peers.filter { other ->
            result.alerts.any { it.eventId == other.eventId && it.alertType == "first" }
        } else emptyList()
        val text = when {
            upgrade -> "${prefix}目标风险升高，请注意"
            event.classId == 0 && eligiblePeers.size > 1 -> "${prefix}有多名行人"
            else -> "${prefix}有${Labels.detectionNames.getOrElse(event.classId) { "目标" }}"
        }
        return PresentedAlert(selected, text, important, if (event.classId == 0 && eligiblePeers.size > 1) result.alerts.filter { it.eventId != selected.eventId && it.eventId in eligiblePeers.map(EventSnapshot::eventId) } else emptyList(), direction = dir)
    }
    fun accepted(presentation: PresentedAlert, result: StepResult, nowMs: Long) {
        if (!presentation.important) lastOrdinaryAt = nowMs
        val ids = (presentation.merged + presentation.alert).map { it.eventId }.toSet()
        result.frame.observations.filter { it.eventId in ids }.forEach { o ->
            val geo = o.features?.spatial ?: return@forEach
            val id = o.eventId ?: return@forEach
            spoken += Spoken(id, o.classId, direction(id, geo.centerXY[0]), geo.bboxNormalized, result.frame.timestampMs)
        }
    }
    fun deadline(nowMs: Long) = nowMs + config.expiryMs

    fun deadline(nowMs: Long, cameraSourceMs: Long?): Long =
        if (cameraSourceMs == null) deadline(nowMs)
        else if (!ResultFreshness.isCurrent(cameraSourceMs, nowMs)) nowMs
        else minOf(deadline(nowMs), cameraSourceMs + ResultFreshness.MAX_AGE_MS)
}
