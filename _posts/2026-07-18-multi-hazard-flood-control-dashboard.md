---
title: "Greater Manila Multi-Hazard & Flood Control Investment Dashboard"
date: 2026-07-18
categories: ['Project']
tags: ['Python', 'Streamlit', 'GeoPandas', 'Folium', 'Plotly', 'GIS', 'Spatial Analysis', 'Data Engineering', 'Public Policy']
math: true
image:
  path: /assets/Media/Multi_Hazard_Flood_Control_Dashboard/choropleth.png
---

<!--
<div style="width:100%; min-height:360px; display:flex; align-items:center; justify-content:center; border:2px dashed #ccc; border-radius:8px; background:#fafafa; margin-bottom:1.5rem;">
  <p style="color:#888; text-align:center; padding:1rem;">
    🎬 <em>Video placeholder: embed a walkthrough of the dashboard here (a YouTube iframe like the one in my previous post works well).</em>
  </p>
</div>
-->
<style>
  .preview-img { display: none; }
</style>
*Built together with Val Eltagonde.*

Val Eltagonde and I built a dashboard that overlays PAGASA/Project NOAH's storm surge, flood, and landslide hazard layers with the Department of Public Works and Highways' flood control project records. It covers the five provinces that make up the Greater Manila Area (Metro Manila, Bulacan, Cavite, Laguna, and Rizal, together known as "NCR Plus"). The [code is on GitHub](https://github.com/KGalapon/Multi-Hazard-Map-NOAH-Flood-Control-Projects). 

In the Philippines, hazard maps and infrastructure spending records are kept in separate places. A planner who wants to know where risk is highest and mitigation is weakest has to cross-reference a NOAH shapefile against a DPWH project list by hand, one municipality at a time. The dashboard puts both in one view. I wanted it to answer three questions:

- Where in the Greater Manila Area is compound hazard risk (storm surge, flood, and landslide occurring together) highest?
- Which municipalities have serious hazard exposure but little or no flood-control investment to show for it?
- Is the ₱122.9 billion already spent across 2,245 recorded projects in this region going where the risk is?

I found dashboards for hazard maps alone and for project spending alone, but none that showed both at the municipality level while accounting for overlapping hazards instead of averaging them away. This turned out to be a GIS data engineering problem first and a modeling problem second.

## Data Sources and Scope

Three sources feed the dashboard. Project NOAH (Nationwide Operational Assessment of Hazards), maintained by the University of the Philippines, supplies the hazard geometry: separate shapefiles per province for storm surge, flood, and landslide, each polygon carrying a severity class. DPWH's flood control project records, released publicly on Kaggle, supply the money and location side: contract cost, dates, and coordinates for thousands of individual projects. GADM 4.1 supplies the administrative boundaries that tie the other two together. None of the three was built to be joined to the others, which is most of what the ETL step below deals with.

I scoped the project early instead of covering the whole country. A nationwide rollout means 81 provinces and roughly 1,647 municipalities, and NOAH ships hazard files per province per hazard type, so the workload is large. Hence, `config.FOCUS_NAME_1_SCOPE` limits the ETL and the app to the Greater Manila Area's five provinces (113 municipalities) as the first working slice. It is a single config constant, so scaling back out to the whole country means changing one line, not rewriting the pipeline.

## Building the Master Table

The ETL script (`etl/build_master_table.py`) is the only place spatial joins happen. The Streamlit app never touches raw geometry live: everything it reads comes from a precomputed Parquet table and a simplified GeoJSON, both regenerated only when the source data changes.

Most of the work here was reconciling three sources that disagreed in small, specific ways:

- GADM only has two administrative levels for the Philippines (province and municipality) and no region layer, so PSA's 17-region grouping had to be attached through a hand-built crosswalk.
- The DPWH CSV has no status field. The original spec assumed Completed, Ongoing, and Proposed, but the real extract only has start and completion dates, and every row already has one, so every project is treated as completed.
- Projects are matched to municipalities by a point-in-polygon spatial join on each project's latitude and longitude, with a nearest-neighbor fallback for points that land just outside GADM's generalized coastline. I did not match the CSV's free-text municipality names against GADM's spelling, which avoids a whole category of naming mismatches (e.g., Cotabato vs. North Cotabato, Metro Manila vs. Metropolitan Manila).

Hazard files stay unmerged by province. Merging first would hold every province's polygon geometry in memory at once, and the overlay step only needs one province's file at a time. It also matches how NOAH distributes the data, so `find_province_hazard_file()` matches a filename to a province by substring (case- and spacing-insensitive) and loads only what a municipality needs. The cost is more filename-matching logic in the ETL. The benefit is that a single corrected province file can be dropped in and re-run without touching any other province's processed data.

## Scoring: The Composite Multi-Hazard Index

Each hazard layer is overlaid with municipal boundaries, and every polygon carries a severity class of Low (1), Medium (2), or High (3). A municipality's score for one hazard is the area-weighted mean of that class across the portion of its area the hazard geometry covers, normalized to a 0-1 scale by dividing by the highest class present in that layer's own data (almost always 3, but detected per file instead of assumed).

A municipality with no hazard geometry for a given type is left undefined instead of scored zero, and it is shown gray on the map. An inland town has simply not been assessed for storm surge, and scoring that a 0 would understate its composite risk once the hazards are combined. The one exception is storm surge in a landlocked province: Laguna and Rizal's only "coastline" is a lake, so a missing storm-surge file there is treated as a real, known 0.

The three per-hazard scores combine into one 0-100 Composite Multi-Hazard Index:

$$
\text{CMHI} = 100 \times \left(1 - \prod_{h \in H} (1 - s_h)\right)
$$

where $$H$$ is the set of hazards applicable to a municipality and $$s_h$$ is its normalized score for hazard $$h$$. CMHI behaves like a soft maximum, not a plain average. A single dominant hazard pushes the score close to its own value, and each additional hazard pushes it higher instead of diluting it. For example, a town scoring 0.9 for landslide but only 0.1 each for flood and storm surge lands around 37 under a plain average, but around 92 under this formula. Two simultaneous medium hazards (0.5 and 0.5) score 75, which is worse than either alone.

However, the formula has the shape of a probabilistic OR, which is a design choice and not a statistical claim. Storm surge, flood, and landslide are not independent, since the same weather system often drives more than one at once in a coastal municipality. CMHI is a relative prioritization score, not a calibrated probability.

Hazard exposure alone does not show where to act, so I added a gap score:

$$
\text{gap\_score} = \text{CMHI} \times \frac{1}{1 + n_{\text{projects}}}
$$

A high-hazard municipality with zero existing projects surfaces at the top of this ranking, and even a single existing project discounts the score meaningfully. In the processed data, Doña Remedios Trinidad, Bulacan has the highest CMHI in the Greater Manila Area at roughly 37.6, with zero flood control projects recorded against it, so its gap score is simply its CMHI. This is the top row of the real ranking, not a case built to demonstrate the formula, and it is the kind of municipality the dashboard is meant to surface.

## What's in the Dashboard

The app is a single Streamlit page, but it is several linked views over the same 113-municipality table:

- **Composite Multi-Hazard Risk choropleth**: the main map, with municipalities colored by CMHI. Gray means not yet assessed for at least one hazard, not low risk. Clicking a municipality drives every panel below it.
- **Municipality Profile**: CMHI, per-hazard severity bands, project count, and total contract cost for the current selection.
- **Multi-Layer Hazard & Infrastructure Explorer**: a map clipped to the selected municipality or province, layering hazard polygons and project markers. A full-scope overlay is available but off by default, since the raw hazard layer alone runs into the tens of megabytes.
- **Priority Gap Ranking, Risk-vs-Coverage Quadrant, and Top Provinces/Municipalities by Hazard Index**: three tabs comparing hazard exposure against existing project coverage at the municipality, quadrant, and province level.
- **Regional roll-up**: a stacked severity breakdown per region, per hazard type.
- **Municipal Risk & Coverage Table**: the full filtered table with CSV export.
- **Methodology expander**: the formulas above with a live worked example, so a reader can check how a number was produced without leaving the dashboard.

![Composite Multi-Hazard Risk choropleth](/assets/Media/Multi_Hazard_Flood_Control_Dashboard/choropleth.png)
*Placeholder: screenshot of the CMHI choropleth map, Greater Manila colored by composite hazard score.*

![Priority Gap Ranking and Risk-vs-Coverage Quadrant](/assets/Media/Multi_Hazard_Flood_Control_Dashboard/priority-gap.png)
*Placeholder: screenshot of the Priority Gap Ranking tab, highlighting high-hazard, low-coverage municipalities like Doña Remedios Trinidad.*

## The Unglamorous Parts

Keeping the app fast enough to use took longer than the scoring formula. `st.cache_data` is keyed off each source file's modification time, so re-running the ETL invalidates the app's cache on the next load. This removed a whole category of "why is the dashboard showing stale numbers" debugging.

However, caching does nothing about geometry that is too dense to draw in a browser tab, and NOAH's flood and landslide polygons are considerably denser than GADM's admin boundaries. `config.SIMPLIFY_TOLERANCE` controls display resolution for both the municipality choropleth and the hazard explorer layer, and getting the value right was mostly trial and error. My processed-data folder still has `hazard_display_layers_simplified_final.geojson`, `hazard_display_layers_simplified_thrice.geojson` (which went the wrong direction, at 65MB), and the file the app reads today, `hazard_display_layers_simplified_FINALFINAL.geojson`, at a much more browser-friendly 5.5MB. The naming is embarrassing, but it is an honest record of how tuning a simplification tolerance goes. None of this touches the geometry used to compute `hazard_score_<type>`. Simplification is display-only, kept separate from anything the CMHI formula depends on.

## Points for Improvement and Future Direction

Of course, the dashboard is still a first version. Here are some steps that I believe will improve it:

- Extend `FOCUS_NAME_1_SCOPE` back to the full 81 provinces and roughly 1,647 municipalities. The ETL and the app do not need to change, but the hazard files need to be available at that scale, and the simplification problem above means the memory and rendering budget should be tested before flipping that switch.
- Put the app on a public URL instead of running it locally. This has been blocked mostly on finishing the hazard-data ingestion for every province, not on any deployment obstacle.
- Stress-test the equal-weighting assumption behind CMHI (each hazard counts 1/3 regardless of local context). A province where landslide risk dominates flood risk might deserve a different weighting, and the "Advanced" weighting recompute already in the app is the place to explore that.

Working on this taught me more about spatial data engineering than about machine learning, which I did not expect going in. Some important learnings were:

- performing spatial joins and area-weighted overlays with **GeoPandas** and **Shapely**
- reconciling three real-world datasets whose schemas quietly disagreed with a written spec
- separating an offline ETL step from a cached, read-only app, instead of computing anything live
- choosing a geometry-simplification tolerance for web maps without corrupting the numbers the formulas depend on
- designing a composite scoring formula (complement-product aggregation) that behaves sensibly under missing data instead of failing on it

If this dashboard, or the reasoning behind it, ever reaches someone who decides where the next flood-control peso goes, that is the result I care about.

This dashboard was built by Karl Galapon and Val Eltagonde.

Thank you for reading!
