# Absenteeism at work: are the clusters real?

[![CI](https://github.com/piotr-druzdzel/Clustering-Absenteeism/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Clustering-Absenteeism/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**A clustering algorithm returns clusters from any table, whether it has groups or not. This study of three years of absences at a courier company tests whether its clusters are there at all, and shows what the data support when they are not.**

The analysis is in [one notebook](absenteeism_clustering.ipynb) that runs in about two minutes. The data hold 740 records, but only 36 employees, and that decides most of what follows.

![Two charts of the dispersion that clusters explain beyond reference data without groups. For the 36 employees the line stays inside the band of tables without groups; for the 696 absences it jumps to 3.3 percentage points with two clusters and gains nothing after that.](images/structure.png)

## In short

- **Clustering the records rediscovers the staff list.** Every record repeats the attributes of its employee. On these attributes the best-looking clustering of the 740 records has 36 clusters, one per employee.
- **The 36 employees show no groups.** Three algorithms explain no more in the real employees than in tables without groups (p-values from 0.16 to 1.00). Groups one standard deviation apart would have been found in 88% of the trials.
- **The absences come in two kinds:** appointments of about 2 hours, and sick leave, mostly of a day or more. They are kinds of absence, not of people: 25 of the 26 employees with at least five absences have both.
- **7 of the 36 employees account for half of the hours** (95% interval: 5 to 9), and so do few absences: the 6% that last more than two working days make up 42% of the hours.
- **Counting records instead of people overstates what is known.** Resampling employees gives intervals 2.5 times as wide for the links between personal attributes and the length of an absence. No attribute explains the total hours of an employee.

## Findings

### 1. Cluster the records, and you find the staff list

![Two line charts for k-means with 2 to 36 clusters on the 740 records. On the personal attributes the silhouette score and the agreement with the employee number both climb to 1.0 at 36 clusters. On all columns the silhouette score stays near 0.2, and the agreement reaches 0.77.](images/records.png)

Age, commute, family and the other personal attributes never change within an employee, so the 740 records contain 36 different people and hundreds of copies. On these attributes the silhouette score, the usual guide to the number of clusters, climbs from 0.22 with two clusters to 1.00 with 36, where every cluster is one employee. With all columns included, 66% of the variance still lies between employees, and the clusters agree with the employee number up to an adjusted Rand index of 0.77.

There are two sound questions instead, each with its own table: groups of **employees** (36 rows) and groups of **absences** (696 rows, described by the absence alone).

### 2. The employees show no groups

![Four scatter plots of 36 points, each coloured by k-means with three clusters. One shows the real employees, three show shuffled columns; they look alike, with silhouette scores between 0.09 and 0.12.](images/lineup.png)

One of these panels shows the real employees, the others show the same columns with their values dealt out at random. (The real one is D.) The clusters look equally convincing, so the test compares numbers: how much k clusters explain in the real table, and in reference tables that have no groups by construction. The p-value is the chance of a surplus this large, for any k from 2 to 8, without groups.

| Reference without groups | k-medoids | k-means | Ward |
|:--|--:|--:|--:|
| Employees, shuffled columns | 0.48 | 0.16 | 0.39 |
| Employees, one correlated cloud | 0.84 | 1.00 | 0.99 |
| Absences, shuffled columns | **0.005** | **0.005** | **0.005** |
| Absences, shuffled within each employee | **0.005** | **0.005** | **0.005** |

*p-values. For the absences 0.005 is the smallest value that 199 reference tables can give.*

Nothing in the first two rows points to types of employees. The test is not blind either: with three groups planted into shuffled employees, one standard deviation apart in every numeric attribute, it raises the alarm in 88% of the trials. Stability, a common argument for clusters, would have been no help: many of the shuffled tables have clusters that are at least as stable as the real ones.

### 3. The absences come in two kinds

![Histogram of the length of the absences by kind of reason: appointments take mostly 1 to 4 hours, diagnoses mostly 8 hours or more, and only 8 of 696 absences last between 5 and 7 hours.](images/kinds.png)

Among the absences there is structure, even against a reference in which every employee keeps their own mix of reasons, lengths and days. The first split brings the whole surplus:

| Cluster (k-medoids) | Absences | Appointments | Diagnoses | Unjustified | Median length | A day or more |
|:--|--:|--:|--:|--:|--:|--:|
| Short | 408 | 383 | 14 | 11 | 2 hours | 12% |
| Long | 288 | 18 | 248 | 22 | 8 hours | 77% |

The lengths show the same divide without any algorithm: 59.9% of the absences last up to 4 hours, 38.9% a working day of 8 hours or more, and 1.1% something in between. Of the appointments, 15% take a day or more (95% interval: 9% to 28%), of the absences with a diagnosis 70% (61% to 80%).

K-means also stops at two clusters. Ward's method stops at three, because it first sets apart the few unjustified absences and one of the seasons. The two kinds are robust, a finer typology is not: with a fifth of the employees left out, two clusters come back with an agreement of 0.88, three with 0.60.

### 4. A few employees and a few long absences account for most of the hours

![Cumulative share of the hours against the employees ranked by their hours: 7 employees account for 53%, far above the grey band of 30% to 38% that chance would give.](images/concentration.png)

Seven employees hold 53% of the 5,124 hours. If the same absences had hit the 36 employees at random, the top seven would hold about 34%. It is not only bad luck: who was absent often in the first 18 months tends to be absent often in the last 18 (rank correlation 0.67, 95% interval 0.40 to 0.83). Long absences weigh most: the 44 that exceed two working days are 6.3% of all absences and 41.7% of the hours, spread over 16 employees.

### 5. Musculoskeletal diseases and injuries lead, but the ranking is uncertain

![Share of the hours by reason with two 95% intervals each: diseases of the musculoskeletal system 16%, injury and poisoning 14%, medical consultation 8%, and twelve more reasons below; the intervals overlap widely.](images/reasons.png)

Diseases of the musculoskeletal system (16.4% of the hours) and injuries (14.2%) come first, together 30.7% with a 95% interval from 20.3% to 41.2%. The order is not settled: musculoskeletal diseases lead in 63% of the resamples. From the third place on, the intervals overlap so much that a ranking would be reading noise.

### 6. Count people, not records

![Rank correlation of eleven personal attributes with the length of an absence, with two 95% intervals each; when employees are resampled the intervals are 2.5 times as wide and only transport expense and children stay above zero.](images/attributes.png)

Treated as 696 independent observations, the absences show four attributes with a clear link to their length. Resampling whole employees keeps the same correlations and gives intervals 2.5 times as wide. Two links remain, both weak: transport expense (0.23, from 0.08 to 0.36) and children (0.21, from 0.03 to 0.34). With eleven attributes tried, that is a hint at best. For the total hours of an employee no attribute stands out: the strongest correlation is 0.25, and chance alone gives one that strong in 81% of the cases.

## Method

```mermaid
flowchart LR
    A["UCI archive<br/>SHA-256 checked"] --> B["740 records"]
    B --> C["36 employees<br/>11 personal attributes"]
    B --> D["696 absences<br/>reason, length, weekday, season"]
    C --> E["3 algorithms,<br/>1 to 8 clusters"]
    D --> E
    F["Reference tables<br/>without groups"] --> G["Do clusters explain more<br/>than in the reference?"]
    E --> G
    D --> H["Hours by employee, reason, attribute;<br/>intervals from resampled employees"]
```

| | |
|:---|:---|
| Mixed data | k-medoids on the Gower distance; k-means and Ward's hierarchical clustering on standardised numbers and weighted category columns, as in factor analysis of mixed data. The length of an absence is on a log scale. |
| Test for groups | The share of the dispersion that k clusters explain, minus its mean over reference tables: the idea of the gap statistic. The largest surplus over all k is compared with the largest surplus of each reference table, so trying several k is paid for. |
| References | Shuffled columns; a Gaussian copula with the values and correlations of the real columns but a single cloud (employees); columns shuffled within each employee (absences). |
| Number of clusters | 1 unless the test rejects "no groups" at 5%; otherwise the first k whose surplus the next one does not beat by more than a standard error. |
| Uncertainty | 95% bootstrap intervals that resample whole employees with all their absences. |
| Reproducibility | One seed for every random number, a lockfile for every dependency, a checksum for the data file. |

## Limits

- **36 employees are few.** Planted groups only half a standard deviation apart are found in 11% of the trials, hardly more than the false alarms (7%). Subtle groups cannot be ruled out.
- **The file does not say who was employed when.** Some employees may have few absences because they joined late or left early, so part of the concentration may be time at the company.
- **The two kinds rest on the reason codes of the source.** Diagnoses, appointments and unjustified absences are its own division; the lengths support it.
- **One company in Brazil, 2007 to 2010.** The intervals say how much the results depend on who is in the data, not whether they hold elsewhere.
- **Links are not causes**, and the attributes describe people only as far as the file does.

The people are anonymous, but the data are about their health. The project therefore reports groups, never single employees, and names a reason only if at least five employees were absent for it.

## Data

[Absenteeism at work](https://archive.ics.uci.edu/dataset/445/absenteeism+at+work) from the UCI Machine Learning Repository: the records of absenteeism at a courier company in Brazil from July 2007 to July 2010. It is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Citation, as the repository asks:

> Martiniano, A. & Ferreira, R. (2012). Absenteeism at work [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X882

The data are not part of this repository. The notebook downloads the archive from UCI on its first run, checks `Absenteeism_at_work.csv` against its SHA-256 checksum, and keeps it in `data/`, which git ignores.

Of the 740 records, 696 are absences of at least an hour. The other 44 have no hours: 40 disciplinary entries and 4 others, among them placeholders for employees who were never absent. One record is filed under the wrong employee: all its personal attributes are those of a colleague, and the notebook moves it there.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
make setup        # install the locked dependencies
make notebook     # download the data, run the notebook, rewrite the charts and results/summary.json
make ci           # lint (the notebook included), types and tests
```

Every chart and every number in this README is written by the notebook, and a test checks that the README quotes `results/summary.json` correctly.

## Project structure

```
absenteeism_clustering.ipynb      the analysis
src/absenteeism/data.py           download with checksum, one table per employee and one per absence
src/absenteeism/clusters.py       clustering of mixed data, references without groups, the test
src/absenteeism/uncertainty.py    bootstrap by employee, measures of concentration
tests/                            tests of the helpers, and of the numbers in this README
results/summary.json              the numbers quoted above, written by the notebook
images/                           the charts above, written by the notebook
```

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The dataset is not covered by it: it is downloaded from the UCI Machine Learning Repository and keeps its own licence (CC BY 4.0).
