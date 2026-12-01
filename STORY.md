# Repayment Drift
## A presentation script

### The problem

“Imagine a credit-card issuer has 600 review slots and 5,996 accounts.
Two customers have the same repayment status this month. One had repeated
delays earlier in the year. The other has been steady. Do they belong in
the same place in the queue?”

The question is about what you can do with a fixed number of reviews. A
good ranking puts more customers who actually default near the front,
where the team has time to look.

### The approach

“We built three versions of the same experiment. The first saw only the
most recent month. The second saw the six monthly repayment statuses,
bills and payments. The third saw those same records plus summaries,
such as the longest run of delays and whether flagged delays became
more frequent. If the second beats the first, keeping raw history helps.
If the third beats the second, the summaries earn their place.”

The three views were tested with logistic regression, random forest, and
histogram gradient boosting. The common background inputs were age and
credit limit.

### How we tested it

“We started with 30,000 historical customer records. We kept identical
predictor profiles together and set aside validation customers to choose
the primary model. Each of the nine combinations had 30 candidates and
the same five training folds. We froze the choices before scoring 5,996
held-out customers. Then we made each strategy use the same number of
review slots.”

At 5%, 10%, and 20% capacity, we compared the primary model with a
latest-status rule and random selection. The main workload comparison
uses the top 10%. Paired intervals account for the same customers and
duplicate-profile groups appearing in each comparison.

### What we found

“History improved the ranking. Across all three model families, raw
history increased average precision by 0.024 to 0.042 on the test
sample. All three paired uncertainty intervals stayed above zero. The
engineered summaries added only 0.001 to 0.005, and those intervals all
included zero. So the data support keeping the monthly records. They
give weaker evidence for the extra feature engineering.”

For the pair in the opening, consider the group with the same latest
status code of 0. In the held-out data, 257 of 2,538 customers with a
stable path defaulted (10.1%). Among customers with fewer flagged delays
in the recent window than the earlier one, 83 of 330 defaulted (25.2%).
That is one example of information the latest status by itself leaves out.

### What it means for the review queue

“With 600 slots, the selected boosting model captured 431 defaults.
The latest-status rule captured 422, and random selection would capture
about 132 on average. That is nine more defaults for the same
workload compared with the status rule, with a paired 95% interval of
roughly one to 22 more.”

| Review slots | Selected model | Latest-status rule | Random expectation |
| ---: | ---: | ---: | ---: |
| 300 (5%) | 232 | 204 | 65.8 |
| 600 (10%) | 431 | 422 | 131.7 |
| 1,200 (20%) | 695 | 637 | 263.4 |

“The important distinction is that a better overall ranking can yield
only a modest gain at a particular queue size. At 600 slots, the
boosting models using the latest snapshot, raw history, and engineered
history captured 427, 426, and 431 defaults, respectively. So I would
tell an issuer to retain the history and check the gain at the queue
size it actually uses.”

### Where the evidence stops

The data come from one issuer and one 2005 observation window. We
measured which recorded defaults each queue would have surfaced.
Validation on a later customer cohort and the effect of contacting
customers are separate questions.

[Report](report/main.pdf) · [Model metrics](results/test_metrics.csv) · [Capacity results](results/test_capacity.csv) · [Paired intervals](results/test_paired.csv)
