"""Every colour drawn from Python code, defined once and named by meaning.

Widget chrome (panels, buttons, tabs, file cards) is styled in styles/classic.qss.
This module covers canvases, plots, table text and status text. No Qt imports:
result labels and export code use it too.
"""

# Dark canvases. Images, overlays and plots share one background.
CANVAS = "#101820"
CANVAS_TEXT = "#eeeeee"   # text of exported figures
CANVAS_LINE = "#dddddd"   # neutral titles, selection markers and cutoff lines

# Modality: green is in-vivo, magenta is ex-vivo.
INVIVO = "#55ee66"
EXVIVO = "#ee66dd"
INVIVO_RGB = (85, 238, 102)
EXVIVO_RGB = (238, 102, 221)

# Final cell pairs and the current selection.
MATCHED = "#ffdc45"
MATCHED_RGB = (255, 220, 69)
# In the paired-centroid view, the channel-wise maximum of these hues is white.
PAIRED_INVIVO = "#55ff66"
PAIRED_EXVIVO = "#ff66ff"
SELECTED = "#ffffff"

# Count series in Across planes.
SERIES_PRIMARY = "#56b4e9"
SERIES_SECONDARY = "#e69f00"

# Score distribution, as in the original SomaPrint figure: the best-score histogram
# and its mixture fit share one colour; the H0 fit has its own.
SCORE_SIGNAL = "#ffa84d"
SCORE_SIGNAL_RGB = (255, 168, 77)
SCORE_NULL = "#7070ff"
ITERATION_PAIRS = "#42ef68"

# Assessment: green supported, orange uncertain, red not aligned. One meaning, two shades:
# darker for text on light panels, a calm mid-tone for points on the dark canvas.
ASSESSMENT_TEXT = {"supported": "#327447", "uncertain": "#946000", "not aligned": "#b33b32"}
ASSESSMENT_NEUTRAL_TEXT = "#53616d"   # execution states that are not assessments
ASSESSMENT_TAG_TEXT = "#ffffff"       # the assessment word on its solid colour tag
ASSESSMENT_ON_CANVAS = {"supported": "#66b270", "uncertain": "#e9a046"}
NOT_ASSESSED_ON_CANVAS = "#888888"

# Text on light chrome.
TEXT = "#202830"
TEXT_SECONDARY = "#53616d"
STATUS = "#176bba"   # the one accent blue, as in styles/classic.qss
STATUS_IDLE = "#344454"
WARNING = "#946000"
NOTICE = "#9a4d00"
ERROR = "#b54725"
ALERT_BACKGROUND = "#fff5e5"
ALERT_TEXT = "#5e451c"
GROUP_ROW = "#edf0f2"
RULE = "#d4d7da"
