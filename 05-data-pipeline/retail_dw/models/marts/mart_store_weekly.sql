-- KPIs hebdomadaires par magasin, avec croissance sur un an (même semaine ISO, année N-1).
with weekly as (
    select
        f.store_id,
        f.state_id,
        d.week_start,
        sum(f.revenue)                                  as revenue,
        sum(f.units)                                    as units,
        count(distinct case when f.units > 0 then f.item_id end) as active_items,
        sum(case when f.is_promo then f.revenue else 0 end) / nullif(sum(f.revenue), 0) as promo_revenue_share,
        count(distinct f.sales_date)                    as n_days
    from {{ ref('fct_sales_daily') }} f
    join {{ ref('dim_date') }} d on d.date_day = f.sales_date
    group by all
)
select
    w.*,
    w.revenue / nullif(w.units, 0)                                       as avg_unit_price,
    w.revenue / nullif(ly.revenue, 0) - 1                                as revenue_yoy_growth
from weekly w
left join weekly ly
    on ly.store_id = w.store_id
   and ly.week_start = w.week_start - interval 364 day
where w.n_days = 7   -- semaines complètes uniquement
