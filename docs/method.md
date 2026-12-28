# How a cheap choice is judged

**What can't be claimed.** All totals of these runs were public before we began, and models' makers may
have trained on the well-known tasks. So this is not a blind test. It is the reason the rule below is
mechanical: nobody picks a model, or a pair of models, by hand.

**Nothing has been measured yet.** The code so far downloads the recorded runs and counts what is in
them. The rule isn't in it.

## The question

What does a cheap choice of model cost you, on tasks it wasn't chosen by, and as newer models come
out? The cheap choice is always shown beside the dear choice of the same day.

## Recorded runs

Other people ran agents and models on public sets of tasks and published what happened: for each task
whether it was solved, or what was answered, and in most cases the tokens or the cost. We run no model
and pay for none. What is chosen is a **set-up**: a model with its settings and, for software work, the
agent program it ran in. [Recorded runs](recorded-runs.md) says which collections are read, what is
missing from them and what has been looked at.

## The rule

It is applied to one kind of work on one day, using only the set-ups that could be had on that day.
The tasks it chooses by are called the evidence.

1. **Reference:** the set-up that solved the largest share of the evidence tasks, the cheaper one if
   two are level.
2. **Cheaper:** a set-up whose average cost per evidence task is completely known and is at most half
   of the reference's.
3. **Looks good enough:** even a cautious estimate, from the evidence, of how far it trails the
   reference stays within a margin set for that kind of work.
4. **Pick:** the cheapest set-up that is cheaper and looks good enough, and if there is none, the
   reference itself.
5. **Judged** only on tasks the rule hasn't seen: the pick and the reference are compared there, task
   by task.

The margin and everything else that has to be set will be written in a file of their own and made
public before the tasks used for judging are read.
