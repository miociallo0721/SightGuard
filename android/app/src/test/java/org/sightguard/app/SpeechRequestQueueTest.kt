package org.sightguard.app

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SpeechRequestQueueTest {
    @Test
    fun queueKeepsOneRequestAndImportantRequestCanReplaceNormal() {
        val queue = SpeechRequestQueue()
        val first = request("normal-1")
        val second = request("normal-2")
        val important = request("important", important = true)

        assertTrue(queue.offer(first).accepted)
        assertFalse(queue.offer(second).accepted)
        val replacement = queue.offer(important)

        assertTrue(replacement.accepted)
        assertEquals(first, replacement.replaced)
        assertEquals(important, queue.take())
        assertNull(queue.peek())
    }

    @Test
    fun importantQueuedRequestCannotBeReplacedByNormalRequest() {
        val queue = SpeechRequestQueue()
        val important = request("important", important = true)

        assertTrue(queue.offer(important).accepted)
        assertFalse(queue.offer(request("normal")).accepted)
        assertEquals(important, queue.peek())
    }

    @Test
    fun expiredWaitingRequestIsRemovedBeforeItBlocksNewWork() {
        val queue = SpeechRequestQueue()
        val expired = request("expired", validUntilElapsedMs = 100L)

        assertTrue(queue.offer(expired).accepted)
        assertEquals(expired, queue.discardExpired(nowElapsedMs = 100L))
        assertNull(queue.peek())
        assertTrue(queue.offer(request("retry")).accepted)
    }

    @Test
    fun importantOnlyPreemptsAnActiveNormalRequest() {
        val activeNormal = request("active")
        val activeImportant = request("active-important", important = true)

        assertFalse(SpeechRequestRules.preempts(request("normal-next"), activeNormal))
        assertTrue(SpeechRequestRules.preempts(request("important-next", important = true), activeNormal))
        assertFalse(SpeechRequestRules.preempts(request("important-next", important = true), activeImportant))
    }

    @Test fun queuedTargetCannotOutliveItsDelayedCameraFrame() {
        val presenter = AlertPresenter()
        val deadline = presenter.deadline(1400, cameraSourceMs = 0)
        assertEquals(1500L, deadline)
        val queue = SpeechRequestQueue()
        val target = request("target:1:0", validUntilElapsedMs = deadline)
        assertTrue(queue.offer(target).accepted)
        assertNull(queue.discardExpired(1499))
        assertEquals(target, queue.discardExpired(1800))
        assertNull(queue.take())
        assertEquals(1400L, presenter.deadline(1400, 1401))
        assertEquals(1400L, presenter.deadline(1400, -1))
        assertEquals(3400L, presenter.deadline(1400, cameraSourceMs = null))
        assertEquals(1200L, AlertPresenter(PresentationConfig(expiryMs = 200)).deadline(1000, 900))
    }

    @Test fun sceneInvalidationPreservesIndependentHealthAndSystemPrompts() {
        for (id in listOf("target:1", "semantic:1", "overview-1", "local-space:1"))
            assertTrue(SpeechRequestRules.dependsOnScene(id))
        for (id in listOf("watchdog-1", "status-aux-1", "failure-1", "health:1"))
            assertFalse(SpeechRequestRules.dependsOnScene(id))
        val urgent = request("target:1", important = true)
        val status = request("status-aux-1")
        assertTrue(SpeechRequestRules.preempts(urgent, status))
        assertFalse(SpeechRequestRules.preempts(status, urgent))
    }

    @Test
    fun expiryBoundaryIsExclusive() {
        val request = request("short-lived", validUntilElapsedMs = 100L)

        assertFalse(SpeechRequestRules.isExpired(request, nowElapsedMs = 99L))
        assertTrue(SpeechRequestRules.isExpired(request, nowElapsedMs = 100L))
        assertTrue(SpeechRequestRules.isExpired(request, nowElapsedMs = 101L))
    }

    @Test
    fun localPromptUsesOnlyAnExactClipAndReportsItsActualWords() {
        val exact = SpeechPromptCatalog.resolve("前方有汽车，请注意")
        val multiple = SpeechPromptCatalog.resolve("右侧有多名行人")
        val unmatched = SpeechPromptCatalog.resolve("前方有马桶")

        assertEquals("alert_center_car_important", exact.resourceName)
        assertEquals("前方有汽车，请注意", exact.spokenText)
        assertFalse(exact.usedGeneric)
        assertEquals("alert_right_multiple_pedestrians", multiple.resourceName)
        assertEquals("右侧有多名行人", multiple.spokenText)
        assertFalse(multiple.usedGeneric)
        assertEquals("alert_center_target", unmatched.resourceName)
        assertEquals("前方有目标", unmatched.spokenText)
        assertTrue(unmatched.usedGeneric)
    }

    @Test
    fun localCatalogCoversRiskEscalationAndCameraHealthPhrases() {
        val escalationCases = listOf(
            "左侧目标风险升高，请注意" to "alert_left_risk_elevated",
            "前方目标风险升高，请注意" to "alert_center_risk_elevated",
            "右侧目标风险升高，请注意" to "alert_right_risk_elevated",
        )
        val healthCases = listOf(
            "感知暂时受限" to "perception_limited",
            "感知已恢复" to "perception_recovered",
            "摄像头已停止" to "camera_stopped",
        )

        for ((text, resourceName) in escalationCases + healthCases) {
            val selection = SpeechPromptCatalog.resolve(text)
            assertEquals(resourceName, selection.resourceName)
            assertEquals(text, selection.spokenText)
            assertFalse(selection.usedGeneric)
        }
    }

    @Test fun shortTtsKeepsDirectionObjectAndRiskWhileLocalClipsKeepTheirOriginalWords() {
        for ((direction, side) in listOf(Direction.LEFT to "左侧", Direction.CENTER to "前方", Direction.RIGHT to "右侧")) {
            fun target(words: String) = SpeechRequest(side + words, true, "target:1:0", 500, direction)
            val pedestrian = target("有行人")
            assertEquals("${side}行人", pedestrian.ttsText())
            assertEquals("${side}有行人", SpeechPromptCatalog.resolve(pedestrian.text).spokenText)
            assertEquals("${side}多人", target("有多名行人").ttsText())
            assertEquals("${side}风险升高", target("目标风险升高，请注意").ttsText())
            assertEquals("${side}有狗", target("有狗").ttsText())
            assertEquals("${side}有行人", pedestrian.copy(requireExactSpeech = true).ttsText())
            assertEquals("${side}有行人", pedestrian.copy(eventId = "overview-1").ttsText())
            assertEquals("${side}有行人，请注意", target("有行人，请注意").ttsText())
            for (kind in EnvironmentKind.entries) {
                val notice = SpeechRequest(environmentText(kind, direction), false, "semantic:1:0", 500, direction)
                assertTrue(notice.ttsText().startsWith(side))
                assertTrue(notice.ttsText().length < notice.text.length)
                if (kind == EnvironmentKind.STAIRS) assertEquals("${side}楼梯", notice.ttsText())
                if (kind == EnvironmentKind.WALL) assertEquals("${side}墙面", notice.ttsText())
                if (kind == EnvironmentKind.STEP) assertEquals("${side}台阶，请注意", notice.ttsText())
            }
        }
    }

    @Test fun shortHealthPromptsDistinguishLimitedInterruptedAndRestored() {
        for ((full, brief) in mapOf("感知暂时受限" to "感知受限", "视觉感知暂时中断" to "感知中断",
            "感知已恢复" to "感知恢复", "感知已开启" to "感知开启", "感知已停止" to "感知停止")) {
            val request = SpeechRequest(full, true, null, 500)
            assertEquals(brief, request.ttsText())
            assertEquals(full, request.copy(requireExactSpeech = true).ttsText())
        }
        val space = SpeechRequest("画面中央可见地面较连续，通行条件尚未确认。", false, "local-space:1", 500, Direction.CENTER)
        assertEquals(space.text, space.ttsText())
    }

    @Test fun confirmedWallGetsTheNextSlotWithoutCuttingSpeechAndUrgentAlertsStillPreempt() {
        val wall = request("semantic:3:0:WALL:14")
        val stairs = request("semantic:3:0:STAIRS:9")
        val ordinary = request("target:3:0:table")
        val urgent = request("target:3:0:person", important = true)
        val queue = SpeechRequestQueue()
        assertTrue(queue.offer(ordinary).accepted)
        assertEquals(ordinary, queue.offer(wall).replaced)
        assertFalse(queue.offer(ordinary).accepted)
        assertEquals(wall, queue.offer(stairs).replaced)
        assertEquals(stairs, queue.offer(urgent).replaced)
        assertFalse(SpeechRequestRules.preempts(wall, ordinary, started = true))
        assertFalse(SpeechRequestRules.preempts(ordinary, wall, started = true))
        assertTrue(SpeechRequestRules.preempts(urgent, wall, started = true))
        assertFalse(SpeechRequestRules.preempts(wall, urgent, started = true))
    }

    private fun request(
        eventId: String,
        important: Boolean = false,
        validUntilElapsedMs: Long = 1_000L,
    ) = SpeechRequest(
        text = eventId,
        important = important,
        eventId = eventId,
        validUntilElapsedMs = validUntilElapsedMs,
    )
}
