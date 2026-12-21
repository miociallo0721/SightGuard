package org.sightguard.app

/** Fallback stays latched until an explicit, bounded recovery after sustained low load. */
class SemanticResolutionPolicy(
    private val maxAgeMs: Long = 400,
    private val consecutive: Int = 2,
    private val primarySlowLimit: Int = 5,
) {
    init { require(maxAgeMs>0 && consecutive>=2 && primarySlowLimit>0) }
    private var slowObservations = 0
    private var stableSince: Long? = null
    private var lastStable: Long? = null
    private var retryAllowed = true
    var fallback = false; private set
    fun observe(sourceAgeMs: Long, primarySlowFrames: Int, failed: Boolean = false): Boolean {
        if (failed) retryAllowed = false
        slowObservations = if (sourceAgeMs > maxAgeMs || sourceAgeMs < 0) (slowObservations+1).coerceAtMost(consecutive) else 0
        if (failed || slowObservations >= consecutive || primarySlowFrames >= primarySlowLimit) fallback = true
        return fallback
    }

    /** One retry per session, only for load-related fallback, never after a model failure. */
    fun tryRestore(nowMs: Long, healthy: Boolean): Boolean {
        if (!fallback || !retryAllowed) return false
        if (!healthy || lastStable?.let { nowMs - it !in 1..2000 } == true) stableSince = null
        lastStable = nowMs
        if (!healthy) return false
        val since = stableSince ?: nowMs.also { stableSince = it }
        if (nowMs - since < 15000) return false
        retryAllowed = false
        fallback = false
        slowObservations = 0
        return true
    }
}
