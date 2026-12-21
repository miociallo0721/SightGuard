package org.sightguard.app

import org.junit.Assert.*
import org.junit.Test

class SpatialResourcePolicyTest {
    @Test fun twoColdStartOverrunsDoNotDowngradeAndLoadFallbackHasOneBoundedRetry() {
        val policy = SemanticResolutionPolicy(500, 6, 9)
        assertFalse(policy.observe(529, 0))
        assertFalse(policy.observe(508, 0))
        assertFalse(policy.observe(480, 5))
        repeat(5) { assertFalse(policy.observe(501, 0)) }
        assertTrue(policy.observe(501, 0))
        for (time in 0L..14000L step 1000L) assertFalse(policy.tryRestore(time, true))
        assertFalse(policy.tryRestore(15000, false))
        for (time in 16000L..30000L step 1000L) assertFalse(policy.tryRestore(time, true))
        assertTrue(policy.tryRestore(31000, true))
        assertFalse(policy.observe(490, 0))
        assertTrue(policy.observe(490, 9))
        val failed = SemanticResolutionPolicy()
        assertTrue(failed.observe(0, 0, failed = true))
        for (time in 32000L..52000L step 1000L) {
            assertFalse(policy.tryRestore(time, true))
            assertFalse(failed.tryRestore(time, true))
        }
    }
    @Test fun degradedSemanticsCanConfirmBeforeRecoveryExpiresWhileCriticalLoadPauses() {
        val config=EnvironmentConfig()
        val normal=SpatialResourcePolicy.plan(0,false,0,config.sampleIntervalMs)
        assertTrue(normal.depthAllowed);assertFalse(normal.paused)
        for(level in listOf(2,3)) {
            val reduced=SpatialResourcePolicy.plan(level,false,0,config.sampleIntervalMs)
            assertFalse(reduced.paused);assertFalse(reduced.depthAllowed)
            assertTrue(reduced.intervalMs>normal.intervalMs)
            assertTrue("Two fresh observations must fit the event recovery window",reduced.intervalMs<config.recoveryMs)
        }
        assertTrue(SpatialResourcePolicy.plan(4,false,0,config.sampleIntervalMs).paused)
        assertTrue(SpatialResourcePolicy.plan(0,true,0,config.sampleIntervalMs).paused)
        assertTrue(SpatialResourcePolicy.plan(0,false,10,config.sampleIntervalMs).paused)
        val slow=SpatialResourcePolicy.plan(0,false,5,config.sampleIntervalMs)
        assertFalse(slow.depthAllowed);assertTrue(slow.intervalMs<config.recoveryMs)
    }
}
