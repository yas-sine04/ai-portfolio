-- Plusieurs événements peuvent tomber le même jour : on les concatène pour garder une ligne par date.
select
    holiday_date,
    string_agg(holiday_name, ' + ' order by holiday_name) as holiday_name
from {{ source('raw', 'holidays') }}
group by holiday_date
