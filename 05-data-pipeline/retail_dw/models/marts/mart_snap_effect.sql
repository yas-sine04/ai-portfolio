-- Effet des jours SNAP (aide alimentaire fédérale) sur les ventes, par État et catégorie.
with daily as (
    select state_id, cat_id, sales_date, is_snap_day, sum(units) as units
    from {{ ref('fct_sales_daily') }}
    group by all
)
select
    state_id,
    cat_id,
    round(avg(units) filter (where is_snap_day), 1)      as avg_daily_units_snap,
    round(avg(units) filter (where not is_snap_day), 1)  as avg_daily_units_regular,
    round(avg(units) filter (where is_snap_day) / avg(units) filter (where not is_snap_day) - 1, 4) as snap_uplift
from daily
group by state_id, cat_id
order by state_id, cat_id
