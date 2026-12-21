package org.sightguard.app

import org.junit.Assert.*
import org.junit.Test
import org.sightguard.app.core.*

/** Source-time core produces the levels; tests never relabel a score in the UI. */
class AlertPresenterLevelsTest {
    private val config = RiskConfig().let { it.copy(alerts = it.alerts.copy(maxAlertsPerFrame = 8)) }
    private val mobileConfig = config.copy(association = config.association.copy(recoveryWindowMs = 2500.0))
    private fun medium(id: Long, x: Double = 400.0, classId: Int = 0) =
        PDetection(id, classId, Labels.coco80[classId], .9, listOf(x, 200.0, x + 100.0, 400.0))
    private fun high(id: Long, classId: Int = 0) =
        PDetection(id, classId, Labels.coco80[classId], .9, listOf(200.0, 100.0, 800.0, 950.0))
    private class Session(config: RiskConfig) {
        val engine = AssessmentEngine(config)
        val presenter = AlertPresenter()
        private var index = 0
        fun step(time: Long, vararg detections: PDetection) = engine.step(PFrame(index++, time.toDouble(), 1000, 1000, detections.toList()), false)
        fun accept(alert: PresentedAlert, result: StepResult, wallTime: Long) {
            presenter.accepted(alert, result, wallTime)
            (alert.merged + alert.alert).forEach(engine::acceptAlert)
        }
    }

    @Test fun lowIsSilentEvenWhenSchedulerIsConfiguredToExposeLowAlerts() {
        val session = Session(config.copy(alerts = config.alerts.copy(minimumLevel = "LOW")))
        val far = PDetection(1, 0, "person", .9, listOf(0.0, 0.0, 50.0, 50.0))
        session.step(0, far)
        val result = session.step(300, far)
        assertEquals(RiskLevel.LOW, result.frame.events.single().assessment!!.level)
        assertEquals(RiskLevel.LOW, result.alerts.single().riskLevel)
        assertNull(session.presenter.choose(result, 300))
    }

    @Test fun mediumFirstDeliveryUsesOrdinaryCooldownAndAcceptedEventDoesNotRepeat() {
        val session = Session(config)
        session.step(0, medium(1))
        val first = session.step(300, medium(1))
        val presentation = session.presenter.choose(first, 300)!!
        assertEquals(RiskLevel.MEDIUM, presentation.alert.riskLevel)
        assertFalse(presentation.important)
        // Muted/rejected playback has not committed anything and remains retryable.
        assertNotNull(session.presenter.choose(first, 400))
        session.accept(presentation, first, 400)
        assertNull(session.presenter.choose(session.step(600, medium(1)), 600))
        session.step(700, medium(1), medium(2, classId = 1))
        val other = session.step(1000, medium(1), medium(2, classId = 1))
        assertEquals(RiskLevel.MEDIUM, other.alerts.single().riskLevel)
        assertNull(session.presenter.choose(other, 1000))
        for (time in 1300L..3100L step 300L) {
            val ongoing = session.step(time, medium(1), medium(2, classId = 1))
            assertTrue(ongoing.frame.events.all { it.observedNow && it.state == EventState.ACTIVE })
            assertNull(session.presenter.choose(ongoing, time))
        }
        val current = session.step(3400, medium(1), medium(2, classId = 1))
        assertTrue(current.frame.events.all { it.observedNow && it.state == EventState.ACTIVE })
        val released = session.presenter.choose(current, 3400)!!
        assertFalse(released.important)
        session.accept(released, current, 3400)
        assertTrue(session.step(3700, medium(1), medium(2, classId = 1)).alerts.isEmpty())
    }

    @Test fun newHighPersonAndBicycleBypassOrdinaryCooldown() {
        for (classId in listOf(0, 1)) {
            val session = Session(config)
            session.step(0, medium(1, classId = 3))
            val ordinary = session.step(300, medium(1, classId = 3))
            val accepted = session.presenter.choose(ordinary, 300)!!
            assertFalse(accepted.important)
            session.accept(accepted, ordinary, 300)
            session.step(400, medium(1, classId = 3), high(2, classId))
            val urgentResult = session.step(700, medium(1, classId = 3), high(2, classId))
            val urgent = session.presenter.choose(urgentResult, 700)!!
            assertEquals(RiskLevel.HIGH, urgent.alert.riskLevel)
            assertTrue(urgent.important)
            assertEquals(classId, urgentResult.frame.events.single { it.eventId == urgent.alert.eventId }.classId)
            session.accept(urgent, urgentResult, 700)
            assertNull(session.presenter.choose(session.step(1000, medium(1, classId = 3), high(2, classId)), 1000))
        }
    }

    @Test fun samePositionAfterResolutionAllowsNewHighButKeepsOrdinaryMemory() {
        for (urgent in listOf(true, false)) {
            val session = Session(mobileConfig)
            fun target(id: Long) = if (urgent) high(id) else medium(id)
            session.step(0, target(1))
            val first = session.step(300, target(1))
            val accepted = session.presenter.choose(first, 300)!!
            session.accept(accepted, first, 300)
            for (time in 600L..2700L step 300L) {
                assertNull(session.presenter.choose(session.step(time), time))
            }
            val replacement = session.step(3000, target(2))
            assertTrue(replacement.changes.any { it.eventId == accepted.alert.eventId && it.state == EventState.RESOLVED })
            assertNull(session.presenter.choose(replacement, 3000))
            for (time in listOf(3300L, 3600L)) {
                val result = session.step(time, target(2))
                val next = result.alerts.single()
                assertNotEquals(accepted.alert.eventId, next.eventId)
                assertEquals(if (urgent) RiskLevel.HIGH else RiskLevel.MEDIUM, next.riskLevel)
                val proposal = session.presenter.choose(result, time)
                if (urgent) {
                    assertEquals(next, proposal!!.alert)
                    assertTrue(proposal.important)
                    assertTrue(proposal.merged.isEmpty())
                    if (time == 3600L) session.accept(proposal, result, time)
                } else assertNull(proposal)
            }
            assertNull(session.presenter.choose(session.step(3900, target(2)), 3900))
        }
    }

    @Test fun briefHighOcclusionAndTrackIdChangeStayQuietUntilAnotherPersonIsConfirmed() {
        val session = Session(mobileConfig)
        session.step(0, high(1))
        val first = session.step(300, high(1))
        val accepted = session.presenter.choose(first, 300)!!
        session.accept(accepted, first, 300)
        assertNull(session.presenter.choose(first, 300))
        assertNull(session.presenter.choose(session.step(600), 600))
        val recovered = session.step(900, high(2))
        assertEquals(accepted.alert.eventId, recovered.frame.events.single().eventId)
        assertNull(session.presenter.choose(recovered, 900))
        assertNull(session.presenter.choose(session.step(1200, high(2), high(3)), 1200))
        val both = session.step(1500, high(2), high(3))
        assertEquals(2, both.frame.events.count { it.observedNow && it.confirmed })
        val newPerson = session.presenter.choose(both, 1500)!!
        assertNotEquals(accepted.alert.eventId, newPerson.alert.eventId)
        assertEquals(RiskLevel.HIGH, newPerson.alert.riskLevel)
        assertTrue(newPerson.merged.isEmpty())
    }

    @Test fun confirmedMediumToHighEscalationBypassesSameGeometryMemoryAndOrdinaryCooldown() {
        val session = Session(config)
        session.step(0, medium(1))
        val result = session.step(300, medium(1))
        val accepted = session.presenter.choose(result, 300)!!
        session.accept(accepted, result, 300)
        val enlarged = medium(1).copy(bboxXyxy = listOf(250.0, 150.0, 650.0, 900.0))
        // Maintain reliable event identity through moderate geometry changes.
        session.step(700, enlarged)
        val escalation = session.step(1300, enlarged)
        val presentation = session.presenter.choose(escalation, 1300)!!
        assertEquals(accepted.alert.eventId, presentation.alert.eventId)
        assertEquals("escalation", presentation.alert.alertType)
        assertEquals(RiskLevel.HIGH, presentation.alert.riskLevel)
        assertEquals("前方目标风险升高，请注意", presentation.text)
        assertTrue(presentation.important)
        session.accept(presentation, escalation, 1300)
        assertTrue(session.step(1600, enlarged).alerts.isEmpty())
    }

    @Test fun pendingAlertsRequireSameStreamClassDirectionAndActiveRisk() {
        val session = Session(config)
        session.step(0, medium(1))
        val original = session.step(300, medium(1))
        val pending = session.presenter.choose(original, 300)!!
        val frame = original.frame
        val event = frame.events.single()
        val observation = frame.observations.single()
        val features = observation.features!!
        fun supported(latest: RiskFrame) = session.presenter.stillSupported(pending, frame, latest)
        fun moved(center: Double) = frame.copy(observations = listOf(observation.copy(features = features.copy(
            spatial = features.spatial.copy(centerXY = listOf(center, .5))))))
        assertTrue(supported(frame))
        assertFalse(supported(frame.copy(streamId = "another")))
        assertFalse(supported(frame.copy(events = listOf(event.copy(classId = 1)))))
        assertFalse(supported(frame.copy(events = listOf(event.copy(state = EventState.LOST)))))
        assertFalse(supported(frame.copy(events = listOf(event.copy(assessment = event.assessment!!.copy(level = RiskLevel.HIGH))))))
        assertFalse(supported(moved(.9)))
        assertTrue(supported(moved(.64)))
        assertFalse(supported(session.step(600).frame))
    }

    @Test fun backgroundChangeRequiresCurrentTargetAndNeverUsesDropoutTolerance() {
        val session = Session(config)
        session.step(0, high(1))
        val first = session.step(300, high(1))
        val spoken = session.presenter.choose(first, 300)!!
        fun valid(result: StepResult, cut: Boolean = false, playing: Boolean = true) =
            session.presenter.stillSupported(spoken, first.frame, result.frame, playing, cut)
        assertTrue(valid(session.step(400, high(1)), cut = true))
        val dropout = session.step(500)
        assertTrue(valid(dropout))
        assertFalse(valid(dropout, playing = false))
        assertFalse(valid(dropout, cut = true))
        assertFalse(valid(session.step(551)))
        val recovered = session.step(650, high(1))
        assertTrue(valid(recovered, cut = true))
        val observation = recovered.frame.observations.single()
        val features = observation.features!!
        val moved = observation.copy(features = features.copy(spatial = features.spatial.copy(centerXY = listOf(.92, .5))))
        assertFalse(valid(recovered.copy(frame = recovered.frame.copy(observations = listOf(moved))), cut = true))
    }

    @Test fun freshVisiblePersonCanFinishDuringMotionButNotAfterLossOrWrongDirection() {
        val session = Session(config)
        session.step(0, high(1))
        val first = session.step(300, high(1))
        val spoken = session.presenter.choose(first, 300)!!
        val frame = session.step(400, high(1)).frame
        val person = frame.events.single()
        val medium = frame.copy(events = listOf(person.copy(assessment = person.assessment!!.copy(level = RiskLevel.MEDIUM))))
        fun valid(latest: RiskFrame, started: Boolean = true) =
            session.presenter.stillSupported(spoken, first.frame, latest, playing = started, sceneChanged = true)
        assertTrue(valid(frame))
        assertTrue(valid(medium))
        assertFalse(valid(medium, false))
        assertFalse(valid(session.step(450).frame))
        val obs = frame.observations.single()
        val features = obs.features!!
        assertFalse(valid(frame.copy(observations = listOf(obs.copy(features = features.copy(
            spatial = features.spatial.copy(centerXY = listOf(.05, .5))))))))
    }

    @Test fun interruptedTargetRetriesFromCurrentEvidenceAndCommitsOnlyOnCompletion() {
        val session = Session(config)
        session.step(0, high(1))
        val first = session.step(300, high(1))
        val spoken = session.presenter.choose(first, 300)!!
        for (phase in listOf(SpeechPlaybackPhase.ON_START, SpeechPlaybackPhase.CANCELLED)) {
            if (SpeechRequestRules.commitsAlert(phase, health = false)) session.accept(spoken, first, 310)
        }
        assertNull(session.presenter.choose(session.step(500), 500))
        val fresh = session.step(700, high(1))
        val retry = session.presenter.choose(fresh, 700)!!
        assertEquals(spoken.alert.eventId, retry.alert.eventId)
        assertEquals(700.0, retry.alert.timestampMs, 0.0)
        if (SpeechRequestRules.commitsAlert(SpeechPlaybackPhase.COMPLETED, health = false)) session.accept(retry, fresh, 900)
        assertNull(session.presenter.choose(session.step(1000, high(1)), 1000))
        assertTrue(SpeechRequestRules.commitsAlert(SpeechPlaybackPhase.ON_START, health = true))
        assertFalse(SpeechRequestRules.commitsAlert(SpeechPlaybackPhase.COMPLETED, health = true))
    }

    @Test fun pendingGroupIsRevokedWhenOnePersonLeavesAndSurvivorCanRetry() {
        val session = Session(config)
        val first = medium(1, 420.0)
        val second = medium(2, 540.0)
        session.step(0, first, second)
        val original = session.step(300, first, second)
        val group = session.presenter.choose(original, 300)!!
        assertEquals(1, group.merged.size)
        val current = session.step(600, first)
        assertFalse(session.presenter.stillSupported(group, original.frame, current.frame))
        assertTrue(session.presenter.choose(current, 600)!!.merged.isEmpty())
    }

    @Test fun aggregationCommitsOnlyConfirmedEligibleSameDirectionPeople() {
        val session = Session(config)
        val leftPerson = medium(1, 420.0)
        val rightPerson = medium(2, 540.0)
        session.step(0, leftPerson, rightPerson)
        val confirmed = session.step(300, leftPerson, rightPerson, medium(3, 480.0))
        val merged = session.presenter.choose(confirmed, 300)!!
        assertEquals("前方有多名行人", merged.text)
        assertEquals(1, merged.merged.size)
        val candidate = confirmed.frame.events.single { !it.confirmed }
        assertFalse(candidate.eventId in (merged.merged + merged.alert).map { it.eventId })
        session.accept(merged, confirmed, 300)
        val next = session.step(400, leftPerson, rightPerson)
        assertTrue(next.alerts.isEmpty())
        assertNull(session.presenter.choose(next, 400))
    }
}
