#import "@preview/lilaq:0.6.0" as lq

#let rows = csv(sys.inputs.data).slice(1)
#let times = rows.map(row => float(row.at(0)))
#let areas = rows.map(row => float(row.at(1)))
#let event-rows = rows.filter(row => row.at(3) == "1")
#let event-times = event-rows.map(row => float(row.at(0)))
#let event-areas = event-rows.map(row => float(row.at(1)))

#let garnet = rgb("#73000A")
#let rose = rgb("#CC2E40")
#let grid-color = rgb("#ECECEC")
#let axis-color = rgb("#363636")
#let x-maximum = calc.max(..times)
#let raw-y-maximum = calc.max(..areas)
#let y-maximum = calc.min(100, calc.max(10, calc.ceil(raw-y-maximum / 10) * 10))

#set page(width: auto, height: auto, margin: 0.25cm, fill: white)
#set text(font: "New Computer Modern", size: 9pt, fill: black)

#align(center, stack(
  dir: ttb,
  spacing: 0.15cm,
  text(size: 12pt, weight: "medium")[Detected wetted area over time],
  lq.diagram(
    width: 16cm,
    height: 5.6cm,
    xlim: (0, x-maximum),
    ylim: (0, y-maximum),
    xlabel: [Time (s)],
    ylabel: [Wetted area (\%)],
    grid: (stroke: 0.45pt + grid-color),
    legend: if event-rows.len() > 0 {
      (position: top + left, fill: white, stroke: 0.6pt + axis-color, radius: 0pt)
    } else {
      none
    },
    lq.plot(
      times,
      areas,
      stroke: 1.5pt + garnet,
      color: garnet,
      mark: none,
      label: if event-rows.len() > 0 { [wetted area] } else { none },
    ),
    ..if event-rows.len() > 0 {
      (
        lq.scatter(
          event-times,
          event-areas,
          mark: "s",
          size: 2.5pt,
          color: rose,
          stroke: 0.7pt + black,
          label: [whole-image lighting change],
        ),
      )
    } else {
      ()
    },
  ),
))
