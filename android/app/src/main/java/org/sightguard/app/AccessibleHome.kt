package org.sightguard.app

import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.*
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp

/** Ordinary mode contains no algorithm controls; visual and spoken states have separate identities. */
@Composable
fun AccessibleHome(
    perceptionState: String, currentAlert: String, silenceReason: String, recentSpeech: String,
    description: String?, running: Boolean, muted: Boolean,
    onDescribe: () -> Unit, onMute: () -> Unit, onToggle: () -> Unit, onSettings: () -> Unit,
    readDescription: Boolean = false,
    preview: @Composable () -> Unit,
) {
    Surface(Modifier.fillMaxSize()) {
        BoxWithConstraints(
            Modifier.fillMaxSize().safeDrawingPadding().padding(12.dp).semantics { isTraversalGroup = true },
        ) {
            val largeFont = LocalDensity.current.fontScale > 1.4f
            val landscape = maxWidth > maxHeight && maxWidth > 520.dp
            val panelWidth = if (landscape) (maxWidth - 12.dp) / 2 else maxWidth
            val previewHeight = if (largeFont) 130.dp else (maxHeight * .3f).coerceIn(140.dp, 320.dp)
            val previewModifier = Modifier.clip(RoundedCornerShape(12.dp)).background(Color.Black)
                .clearAndSetSemantics {
                    contentDescription = "画面预览，可使用“描述周围”了解环境"
                    traversalIndex = 5f
                }

            val panel: @Composable (Modifier) -> Unit = { modifier ->
                Column(
                    modifier.verticalScroll(rememberScrollState()).semantics { traversalIndex = 1f },
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    Column(Modifier.semantics(mergeDescendants = true) { heading() }) {
                        Text("SightGuard · 视界", style = MaterialTheme.typography.titleLarge)
                        Text(
                            perceptionState, style = MaterialTheme.typography.titleMedium,
                            color = MaterialTheme.colorScheme.primary,
                        )
                    }
                    // Keep controls above variable-length results so updates cannot shift touch targets.
                    HomeActions(
                        largeFont || panelWidth < 330.dp, running, muted,
                        onDescribe, onMute, onToggle, onSettings,
                    )
                    if (!description.isNullOrBlank()) {
                        Column(Modifier.semantics(mergeDescendants = true) {
                            heading()
                            traversalIndex = 2f
                            if (readDescription) liveRegion = LiveRegionMode.Polite
                        }) {
                            Text("周围环境", style = MaterialTheme.typography.titleMedium)
                            Text(description, style = MaterialTheme.typography.bodyLarge)
                        }
                    }
                    // No live region or focus requests on frame updates. Speech history is independent.
                    Card(Modifier.fillMaxWidth().semantics(mergeDescendants = true) {
                        heading()
                        traversalIndex = 3f
                    }) {
                        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            Text(
                                "当前有效提醒", style = MaterialTheme.typography.labelLarge,
                                color = MaterialTheme.colorScheme.primary,
                            )
                            Text(currentAlert, style = MaterialTheme.typography.titleMedium)
                            Text(silenceReason, style = MaterialTheme.typography.bodyLarge)
                        }
                    }
                    Text(
                        "最近播报：$recentSpeech", style = MaterialTheme.typography.bodyLarge,
                        modifier = Modifier.semantics { traversalIndex = 4f },
                    )
                    if (!landscape) {
                        Box(previewModifier.fillMaxWidth().height(previewHeight)) { preview() }
                    }
                }
            }
            if (landscape) {
                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                    Box(previewModifier.weight(1f).fillMaxHeight()) { preview() }
                    panel(Modifier.weight(1f).fillMaxHeight())
                }
            } else {
                panel(Modifier.fillMaxSize())
            }
        }
    }
}

@Composable
private fun HomeActions(
    stacked: Boolean, running: Boolean, muted: Boolean,
    onDescribe: () -> Unit, onMute: () -> Unit, onToggle: () -> Unit, onSettings: () -> Unit,
) {
    val describe: @Composable (Modifier) -> Unit = {
        HomeAction("描述周围", onDescribe, it, 0f)
    }
    val mute: @Composable (Modifier) -> Unit = {
        HomeAction(
            if (muted) "恢复提醒" else "静音提醒", onMute, it, 1f,
            state = if (muted) "已静音" else "未静音", outlined = true,
        )
    }
    val toggle: @Composable (Modifier) -> Unit = {
        HomeAction(
            if (running) "停止感知" else "开始感知", onToggle, it, 2f,
            state = if (running) "感知已开启" else "感知已关闭",
        )
    }
    val settings: @Composable (Modifier) -> Unit = {
        HomeAction("设置", onSettings, it, 3f, outlined = true)
    }
    val gap = Arrangement.spacedBy(8.dp)
    Column(
        Modifier.fillMaxWidth().focusGroup().semantics {
            isTraversalGroup = true
            traversalIndex = 1f
        },
        verticalArrangement = gap,
    ) {
        if (stacked) {
            describe(Modifier.fillMaxWidth())
            mute(Modifier.fillMaxWidth())
            toggle(Modifier.fillMaxWidth())
            settings(Modifier.fillMaxWidth())
        } else {
            Row(horizontalArrangement = gap) {
                describe(Modifier.weight(1f))
                mute(Modifier.weight(1f))
            }
            Row(horizontalArrangement = gap) {
                toggle(Modifier.weight(1f))
                settings(Modifier.weight(1f))
            }
        }
    }
}

@Composable
private fun HomeAction(
    label: String, onClick: () -> Unit, modifier: Modifier, index: Float,
    state: String? = null, outlined: Boolean = false,
) {
    var focused by remember { mutableStateOf(false) }
    val shape = RoundedCornerShape(16.dp)
    val colors = MaterialTheme.colorScheme
    Button(
        onClick = onClick,
        modifier = modifier.heightIn(min = 56.dp).onFocusChanged { focused = it.isFocused }
            .semantics {
                traversalIndex = index
                if (state != null) stateDescription = state
            },
        shape = shape,
        colors = if (outlined) ButtonDefaults.outlinedButtonColors() else ButtonDefaults.buttonColors(),
        border = when {
            focused -> BorderStroke(3.dp, if (outlined) colors.onSurface else colors.onPrimary)
            outlined -> BorderStroke(1.dp, colors.outline)
            else -> null
        },
        contentPadding = PaddingValues(horizontal = 8.dp, vertical = 10.dp),
    ) {
        Text(label, textAlign = TextAlign.Center, style = MaterialTheme.typography.titleMedium)
    }
}
