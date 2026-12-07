with bounds as (
    select min(sales_date) as d0, max(sales_date) as d1 from {{ ref('stg_sales') }}
),
days as (
    select cast(unnest(generate_series(d0, d1, interval 1 day)) as date) as date_day from bounds
)
select
    d.date_day,
    extract(year from d.date_day)                       as year,
    extract(month from d.date_day)                      as month,
    extract(isoyear from d.date_day) * 100 + extract(week from d.date_day) as iso_year_week,
    cast(date_trunc('week', d.date_day) as date)        as week_start,
    dayname(d.date_day)                                 as day_name,
    isodow(d.date_day) >= 6                             as is_weekend,
    h.holiday_name,
    h.holiday_name is not null                          as is_holiday
from days d
left join {{ ref('stg_holidays') }} h on h.holiday_date = d.date_day
