package org.sightguard.app

import org.junit.Assert.*
import org.junit.Test

class AuxiliaryHealthTest {
    private val config = EnvironmentConfig(preferredInputSize = 384)
    private fun evidence(time: Long, size: Int = 384, empty: Boolean = false) = GroundEvidence(
        SpatialFrameKey(1, 0, 1, time.toDouble(), 640, 480, time),
        if (empty) emptyList() else listOf(SemanticCell(.1f, .2f, .3f, .4f, 0, .8f)),
        100, time + 100, "synthetic", "synthetic-$size", size,
    )

    @Test fun loadedFallbackRemainsLimitedUntilPreferredModelProducesEvidence() {
        val waiting = AuxiliaryHealth(true, false)
        assertTrue(waiting.waiting)
        val fallback = waiting.observeSemantics(evidence(100, 256), 200, true, config)
        assertEquals(AuxiliaryState.REDUCED, fallback.semantics.state)
        assertTrue(fallback.limited)
        assertTrue(fallback.detail.contains("部分家具提醒不可用"))
        assertTrue(fallback.detail.contains("降低分辨率"))
        val full = fallback.observeSemantics(evidence(800), 900, true, config)
        assertFalse(full.limited)
        assertFalse(full.waiting)
    }

    @Test fun preferredResolutionStillRequiresEligibleModelForEnabledFurnitureAlerts() {
        val required = config.copy(
            automaticKinds = config.automaticKinds + EnvironmentKind.BED,
            automaticModelRequirements = mapOf(EnvironmentKind.BED to SegFormerModels.DETAIL_SHA),
        )
        val local = AuxiliaryHealth(true, false).observeSemantics(evidence(100), 200, true, required)
        assertEquals(AuxiliaryState.REDUCED, local.semantics.state)
        assertFalse(local.detail.contains("降低分辨率"))
        val reference = evidence(800).copy(modelSha = SegFormerModels.DETAIL_SHA)
        assertEquals(AuxiliaryState.READY, local.observeSemantics(reference, 900, true, required).semantics.state)
    }

    @Test fun failedModelsAreNotRestoredByDepthOrByEmptyStaleOrMismatchedSemantics() {
        var state = AuxiliaryHealth(true, true).problem(AuxiliaryModule.SEMANTICS, AuxiliaryState.UNAVAILABLE)
        state = state.copy(depth = state.depth.result(100, 200, 3000, true))
        repeat(3) { state = state.observeSemantics(evidence(300, empty = true), 450, true, config) }
        state = state.observeSemantics(evidence(500), 1001, true, config)
        state = state.observeSemantics(evidence(1100), 1200, false, config)
        assertEquals(AuxiliaryState.UNAVAILABLE, state.semantics.state)
        assertTrue(state.detail.contains("环境识别不可用"))
        assertNull(state.semantics.lastValidMs)
        state = state.observeSemantics(evidence(1400), 1500, true, config)
        assertEquals(1400L, state.semantics.lastValidMs)
        assertFalse(state.limited)
    }

    @Test fun eachPausedModuleRequiresItsOwnFreshResultAndUsesItsOwnCadence() {
        var state = AuxiliaryHealth(true, true).problem(null, AuxiliaryState.PAUSED)
        state = state.observeSemantics(evidence(0), 100, true, config)
        assertEquals(AuxiliaryState.PAUSED, state.depth.state)
        assertTrue(state.limited)
        state = state.copy(depth = state.depth.result(0, 100, 3000, true))
        assertFalse(state.expire(650).limited)
        assertEquals(AuxiliaryState.STALE, state.expire(3001).semantics.state)
        assertEquals(AuxiliaryState.READY, state.expire(6000).depth.state)
        assertEquals(AuxiliaryState.STALE, state.expire(9001).depth.state)
    }

    @Test fun disabledModulesCannotFailOrBeReenabledByLateResults() {
        val off = AuxiliaryHealth(false, false)
        assertFalse(off.limited)
        assertFalse(off.waiting)
        assertEquals(off, off.problem(null, AuxiliaryState.UNAVAILABLE))
        assertEquals(off, off.observeSemantics(evidence(0), 100, true, config))
    }
}
