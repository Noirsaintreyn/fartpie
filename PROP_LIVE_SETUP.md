# NQ prop engine on the site (prop_live.py) - setup

What it does: the three calendar-flow models (research 894/895) run on NQ 15m vector flips and post each trade to the Futures tab.
You click Confirm (or Skip); a confirm sends the order to TradersPost, which routes it to your Tradovate prop accounts (Lucid / MFFU).
Only admin logins see the panel. Until you finish step 4 every confirm is a dry run (logged, nothing sent).

1. Bars: on Render (service `fartpie`) add env var `PROP_FEED_TOKEN` = any long random string.
   In TradingView add `pine/prop_bar_feed.pine` to an NQ1! (or MNQ1!) 15-minute chart, paste the same string into its Token input,
   create one alert (condition: the indicator, "Any alert() function call", webhook URL `https://fartpie.onrender.com/api/prop/bar`).
   Webhooks need a paid TradingView plan. Until bars arrive the site seeds 60 days of NQ=F 15m history from Yahoo (history only).
2. TradersPost: create a futures strategy, connect your Tradovate login (Lucid / MFFU accounts), subscribe the accounts you want, set it to paper first.
3. On Render add `TRADERSPOST_WEBHOOK_URL` = the strategy's webhook URL.
4. Go live: add `PROP_LIVE=1`. Remove it (or set 0) to go back to dry runs.
5. Futures tab: set eval/funded, the account P&L and floor (eval sizing de-risks like the backtest), contract (blank = automatic quarterly roll).

Orders: entries are market orders with a protective stop at the 15m vector level minus 1 x 15m ATR (the models exit on the vector flip-back close).
Exits show as "Exit now" signals. The 15:55 ET auto-flat (on by default, a setting) is the only order sent without a click.
One position at a time; an unconfirmed entry expires after 20 minutes.
Log: every signal, confirm, skip and order is printed to the Render log with the prefix PROP (state lives in /tmp on the web service and resets on deploy).
Not yet live: RA, M1, R1, ON+, ON-, RULES, S1, V15a (they need the options-gamma inputs and the volume-profile engine).
