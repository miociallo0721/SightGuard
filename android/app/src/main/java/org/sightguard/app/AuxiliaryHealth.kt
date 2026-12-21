package org.sightguard.app

enum class AuxiliaryModule { SEMANTICS, DEPTH }

enum class AuxiliaryState(val label: String, val limited: Boolean = true) {
    OFF("已关闭", false), WAITING("等待有效结果", false), READY("可用", false),
    REDUCED("可用，部分家具提醒不可用"), PAUSED("资源受限，已暂停"),
    UNAVAILABLE("不可用"), STALE("暂无新鲜结果"),
}

data class ModuleHealth(val state: AuxiliaryState, val lastValidMs: Long? = null, val lowerResolution: Boolean = false) {
    val label: String get() = if (state == AuxiliaryState.REDUCED && lowerResolution)
        "已降低分辨率，部分家具提醒不可用" else state.label
    fun problem(problem: AuxiliaryState): ModuleHealth {
        require(problem.limited && problem != AuxiliaryState.REDUCED)
        if (state == AuxiliaryState.OFF || state == AuxiliaryState.UNAVAILABLE) return this
        return copy(state = problem)
    }

    fun result(sourceMs: Long, nowMs: Long, maxAgeMs: Long, valid: Boolean, reduced: Boolean = false): ModuleHealth {
        if (state == AuxiliaryState.OFF || sourceMs < 0 || sourceMs < (lastValidMs ?: 0L)) return this
        if (!valid || nowMs - sourceMs !in 0..maxAgeMs) return problem(AuxiliaryState.STALE)
        return ModuleHealth(if (reduced) AuxiliaryState.REDUCED else AuxiliaryState.READY, sourceMs)
    }

    fun expire(nowMs: Long, timeoutMs: Long): ModuleHealth =
        if (lastValidMs != null && nowMs - lastValidMs > timeoutMs &&
            state in setOf(AuxiliaryState.READY, AuxiliaryState.REDUCED)) problem(AuxiliaryState.STALE)
        else this
}

/** Only evidence updates health. Load summaries, timing strings and unscheduled depth frames do not. */
data class AuxiliaryHealth(
    val semantics: ModuleHealth = ModuleHealth(AuxiliaryState.OFF),
    val depth: ModuleHealth = ModuleHealth(AuxiliaryState.OFF),
) {
    constructor(semantics: Boolean, depth: Boolean) : this(
        ModuleHealth(if (semantics) AuxiliaryState.WAITING else AuxiliaryState.OFF),
        ModuleHealth(if (depth) AuxiliaryState.WAITING else AuxiliaryState.OFF),
    )

    val limited get() = semantics.state.limited || depth.state.limited
    val waiting get() = semantics.state == AuxiliaryState.WAITING || depth.state == AuxiliaryState.WAITING
    val detail get() = listOfNotNull(
        semantics.state.takeUnless { it == AuxiliaryState.READY }?.let { "环境识别${semantics.label}" },
        depth.state.takeUnless { it == AuxiliaryState.READY }?.let { "相对深度${it.label}" },
    ).joinToString("。")

    fun problem(module: AuxiliaryModule?, state: AuxiliaryState): AuxiliaryHealth = copy(
        semantics = if (module != AuxiliaryModule.DEPTH) semantics.problem(state) else semantics,
        depth = if (module != AuxiliaryModule.SEMANTICS) depth.problem(state) else depth,
    )

    fun observeSemantics(evidence: GroundEvidence, nowMs: Long, current: Boolean, config: EnvironmentConfig): AuxiliaryHealth {
        val sourceMs = evidence.key.capturedAtMs
        val valid = current && evidence.cells.isNotEmpty() && evidence.completedAtMs in sourceMs..nowMs && evidence.latencyMs >= 0
        val lower = evidence.inputSize < config.preferredInputSize
        val result = semantics.result(sourceMs, nowMs, config.maxSourceAgeMs, valid,
            reduced = lower || config.automaticModelRequirements.any { (kind, sha) -> kind in config.automaticKinds && sha != evidence.modelSha })
        return copy(semantics = if (result === semantics) result else result.copy(lowerResolution = lower))
    }

    // Health tolerates normal sampling gaps. It never extends an individual notice's validity.
    fun expire(nowMs: Long): AuxiliaryHealth = copy(
        semantics = semantics.expire(nowMs, SpatialSessionAnalyzer.RESULT_TTL_MS),
        depth = depth.expire(nowMs, SpatialSessionAnalyzer.DEPTH_INTERVAL_MS + SpatialSessionAnalyzer.RESULT_TTL_MS),
    )
}
