// Settings > Recommendations — the knobs of engine-built mixes (DailyQ, WeeklyQ).
// Values live in settingsJson under `reco`; writes go through the shared
// settingsBool / settingsSelect / settingsSlider keys ("reco-*").
import QtQuick
import com.blitzfc.qbz
import "../controls"
import "../theme"

Column {
    property bool kioskHost: false
    id: root
    property var doc: ({})
    /// Shared confirmation dialog (SettingsView); null in hosts without one.
    property var confirmHost: null
    readonly property var reco: root.doc.reco || ({})
    // The slider label follows the drag; the store is written on release.
    property int familiarLive: reco.familiarPercent || 0
    property int perArtistLive: reco.tracksPerArtist || 2

    QbzTheme { id: theme }

    // ============================== SOURCES ==============================
    GroupHeader { kioskHost: root.kioskHost; text: QbzSession.tr("SOURCES", QbzSession.trRev) }

    SettingRow { kioskHost: root.kioskHost;
        label: QbzSession.tr("Qobuz suggestions", QbzSession.trRev)
        description: QbzSession.tr("New music that Qobuz suggests for your recent listening.", QbzSession.trRev)
        // The last source that is on cannot be turned off: the mix would be empty.
        rowEnabled: root.reco.useListeningSessions === true
        QbzToggle { kioskHost: root.kioskHost;
            checked: root.reco.useQobuzSuggestions === true
            onToggled: function (v) {
                if (v || root.reco.useListeningSessions === true)
                    QbzBridge.settingsBool("reco-use-qobuz-suggestions", v)
            }
        }
    }
    SettingRow { kioskHost: root.kioskHost;
        label: QbzSession.tr("My listening sessions", QbzSession.trRev)
        description: QbzSession.tr("Tracks you often play together with what you listened to lately, from the listening history on this device.", QbzSession.trRev)
        rowEnabled: root.reco.useQobuzSuggestions === true
        QbzToggle { kioskHost: root.kioskHost;
            checked: root.reco.useListeningSessions === true
            onToggled: function (v) {
                if (v || root.reco.useQobuzSuggestions === true)
                    QbzBridge.settingsBool("reco-use-listening-sessions", v)
            }
        }
    }
    Text {
        visible: root.reco.useQobuzSuggestions !== true
        width: parent.width
        wrapMode: Text.WordWrap
        text: QbzSession.tr("Without Qobuz suggestions, mixes contain only tracks you have played before.", QbzSession.trRev)
        color: theme.textSecondary
        font.pixelSize: root.kioskHost ? theme.fontBody * 1.2 : theme.fontBody
    }

    SettingsSpacer { }
    SettingsDivider { }
    SettingsSpacer { }

    // ============================ MIX BALANCE ============================
    GroupHeader { kioskHost: root.kioskHost; text: QbzSession.tr("MIX BALANCE", QbzSession.trRev) }

    SettingRow { kioskHost: root.kioskHost;
        label: QbzSession.tr("Comfort or discovery", QbzSession.trRev)
        description: QbzSession.tr("The largest share of a mix that may come from your own listening sessions. Lower brings more new music.", QbzSession.trRev)
        rowEnabled: root.reco.useQobuzSuggestions === true && root.reco.useListeningSessions === true
        Row {
            spacing: 12
            QbzSlider { kioskHost: root.kioskHost;
                anchors.verticalCenter: parent.verticalCenter
                minimum: 0
                maximum: root.reco.familiarMax || 60
                value: root.reco.familiarPercent || 0
                onChanged: function (v) { root.familiarLive = v }
                onReleased: function (v) { QbzBridge.settingsSlider("reco-familiar-percent", v) }
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                width: 40
                horizontalAlignment: Text.AlignRight
                text: root.familiarLive + "%"
                color: theme.textSecondary
                font.pixelSize: root.kioskHost ? theme.fontBody * 1.2 : theme.fontBody
            }
        }
    }
    SettingRow { kioskHost: root.kioskHost;
        label: QbzSession.tr("Tracks per artist", QbzSession.trRev)
        description: QbzSession.tr("The most tracks by one artist in a mix.", QbzSession.trRev)
        Row {
            spacing: 12
            QbzSlider { kioskHost: root.kioskHost;
                anchors.verticalCenter: parent.verticalCenter
                minimum: root.reco.tracksPerArtistMin || 1
                maximum: root.reco.tracksPerArtistMax || 4
                value: root.reco.tracksPerArtist || 2
                onChanged: function (v) { root.perArtistLive = v }
                onReleased: function (v) { QbzBridge.settingsSlider("reco-tracks-per-artist", v) }
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                width: 40
                horizontalAlignment: Text.AlignRight
                text: root.perArtistLive
                color: theme.textSecondary
                font.pixelSize: root.kioskHost ? theme.fontBody * 1.2 : theme.fontBody
            }
        }
    }
    SettingRow { kioskHost: root.kioskHost;
        label: QbzSession.tr("Artist variety", QbzSession.trRev)
        description: QbzSession.tr("How strongly a mix spreads its tracks across different artists.", QbzSession.trRev)
        QbzSelect { kioskHost: root.kioskHost; menuWidth: 200
            options: root.reco.varieties || []
            currentIndex: root.reco.varietyIndex || 0
            onSelected: function (i) { QbzBridge.settingsSelect("reco-variety", i) }
        }
    }
    SettingRow { kioskHost: root.kioskHost;
        label: QbzSession.tr("Skip recently played", QbzSession.trRev)
        description: QbzSession.tr("Leave out tracks you played within this time.", QbzSession.trRev)
        QbzSelect { kioskHost: root.kioskHost; menuWidth: 200
            options: root.reco.repeatWindows || []
            currentIndex: root.reco.repeatWindowIndex || 0
            onSelected: function (i) { QbzBridge.settingsSelect("reco-repeat-window", i) }
        }
    }
    SettingsSpacer { }
    SettingsDivider { }
    SettingsSpacer { }

    // ========================== AUDIO ANALYSIS ==========================
    GroupHeader { kioskHost: root.kioskHost; text: QbzSession.tr("AUDIO ANALYSIS", QbzSession.trRev) }

    SettingRow { kioskHost: root.kioskHost;
        label: QbzSession.tr("Analyse my music", QbzSession.trRev)
        description: QbzSession.tr("Measure tempo, loudness and key of your local tracks and of Qobuz tracks already in the playback cache, slowly in the background. Paused while hi-res audio plays. Results stay on this device. %1 tracks analysed.", QbzSession.trRev)
            .arg(root.reco.analysedTracks || 0)
        QbzToggle { kioskHost: root.kioskHost;
            checked: root.reco.analyseAudio === true
            onToggled: function (v) { QbzBridge.settingsBool("reco-analyse-audio", v) }
        }
    }
    SettingRow { kioskHost: root.kioskHost;
        label: QbzSession.tr("Smooth transitions", QbzSession.trRev)
        description: QbzSession.tr("Order mixes so tempo, loudness and key flow from one track to the next. Uses the audio analysis; tracks not analysed yet keep their place.", QbzSession.trRev)
        rowEnabled: root.reco.analyseAudio === true || (root.reco.analysedTracks || 0) > 0
        QbzToggle { kioskHost: root.kioskHost;
            checked: root.reco.smoothTransitions === true
            onToggled: function (v) { QbzBridge.settingsBool("reco-smooth-transitions", v) }
        }
    }

    SettingsSpacer { }
    SettingsDivider { }
    SettingsSpacer { }

    // ============================= LEARNING =============================
    GroupHeader { kioskHost: root.kioskHost; text: QbzSession.tr("LEARNING", QbzSession.trRev) }

    SettingRow { kioskHost: root.kioskHost;
        label: QbzSession.tr("Learn from what I play", QbzSession.trRev)
        description: QbzSession.tr("Remember which mix tracks you play or skip, and rank future mixes by it. Off: mixes use fixed weights and nothing is recorded.", QbzSession.trRev)
        QbzToggle { kioskHost: root.kioskHost;
            checked: root.reco.learnFromListening === true
            onToggled: function (v) { QbzBridge.settingsBool("reco-learn", v) }
        }
    }
    SettingRow { kioskHost: root.kioskHost;
        label: QbzSession.tr("Reset what QBZ learned", QbzSession.trRev)
        description: QbzSession.tr("Forget which mix tracks you played or skipped. Mixes start again from fixed weights. Your listening history is not affected.", QbzSession.trRev)
        SettingsButton { kioskHost: root.kioskHost;
            danger: true
            text: QbzSession.tr("Reset", QbzSession.trRev)
            onClicked: {
                if (!root.confirmHost) {
                    QbzBridge.integrationsAction("reco-reset-learning")
                    return
                }
                root.confirmHost.ask(
                    QbzSession.tr("Reset what QBZ learned", QbzSession.trRev),
                    QbzSession.tr("Forget which mix tracks you played or skipped. Mixes start again from fixed weights. Your listening history is not affected.", QbzSession.trRev),
                    QbzSession.tr("Reset", QbzSession.trRev),
                    function () { QbzBridge.integrationsAction("reco-reset-learning") })
            }
        }
    }

    SettingsSpacer { }
    Text {
        width: parent.width
        wrapMode: Text.WordWrap
        text: QbzSession.tr("These settings apply to DailyQ and WeeklyQ.", QbzSession.trRev)
        color: theme.textSecondary
        font.pixelSize: root.kioskHost ? theme.fontBody * 1.2 : theme.fontBody
    }
}
