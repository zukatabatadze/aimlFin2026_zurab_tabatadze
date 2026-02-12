# DDoS Attack Detection Using Regression Analysis

## Overview

In this task, a web server log file was analyzed in order to find the time interval(s) of a DDoS attack. The provided log file contains HTTP requests with IP address, timestamp, request line, status code, and response size. The goal of this work is to analyze the traffic, extract statistical data, and apply a regression-based method to detect abnormal traffic behavior.

The analysis was implemented in Python using pandas and matplotlib. A regression-style baseline model based on a rolling mean was used to represent normal traffic behavior, and deviations from this baseline were used to detect anomalies.

## Dataset

The log file used in this task is provided by the instructor at the following link:

http://max.ge/aiml_final/zurab_tabatadze_49273_server.log

The same file is uploaded in this GitHub folder as:

**zurab_tabatadze_49273_server.log**

The log file contains **62,315** lines and covers the following time range:

**2024-03-22 18:00:00+0400 – 2024-03-22 19:00:00+0400**

Each log entry contains:
- IP address
- Timestamp
- HTTP request
- Status code
- Response size

## Data Processing

First, the log file was parsed using a regular expression and loaded into a pandas DataFrame. Then the following steps were performed:

- Convert timestamp to datetime format
- Set timestamp as the index
- Aggregate data by minute:
  - Requests per minute
  - Unique IP addresses per minute
  - Error rate per minute (4xx and 5xx responses)

This produced a time series with one-minute resolution.

## Regression Analysis Method

To model normal traffic behavior, a regression-style baseline was built using a rolling mean:

- Window size: 20 minutes  
- Baseline = rolling mean of requests per minute  
- Residual = actual requests per minute − baseline  

This baseline follows the normal trend of the traffic and works as a simple regression smoothing model.

After that, the standard deviation of the residuals was calculated. An anomaly threshold was defined as:

**Threshold = 3 × standard deviation of residuals**

If the absolute value of the residual is greater than this threshold, that minute is marked as an anomaly.

## DDoS Detection Logic

The detection process consists of the following steps:

1. Parse the log file and aggregate requests per minute  
2. Compute the rolling mean baseline (regression model)  
3. Compute residuals between real values and baseline  
4. Compute standard deviation of residuals  
5. Mark anomalies using the 3 × std threshold  
6. Merge close anomalous minutes into continuous time intervals  

This approach allows detecting time intervals with abnormal traffic spikes that are typical for DDoS attacks.

## Results

Using the described method, the following DDoS attack time interval was detected:

**2024-03-22 18:41:00+0400 – 2024-03-22 18:42:00+0400**

During this interval, the number of requests per minute increased extremely compared to normal traffic. For example:

- 2024-03-22 18:42:00+0400: 6066 requests  
- 2024-03-22 18:41:00+0400: 5580 requests  

These values are much higher than the normal baseline and clearly indicate abnormal traffic behavior.

## Visualizations

![Requests per Minute with Baseline and Anomalies](images/req_per_min.png)  
*Figure 1: Requests per minute, baseline (20-min rolling mean), anomalies marked red*

![Residuals and Anomaly Threshold](images/residuals.png)  
*Figure 2: Residuals with 3-std threshold lines*

![Error Rate Percentage Over Time](images/error_rate.png)  
*Figure 3: Error rate (%) per minute*

## Source Code

The Python source code is provided in this folder as:

**ddos_detection.py**

Below are the main fragments of the code used in this task:

```python
# Aggregate requests per minute
requests_per_minute = log_df.resample('min').size()

# Build regression-style baseline using rolling mean
baseline = requests_per_minute.rolling(window=20, center=True, min_periods=1).mean()

# Compute residuals
residual = requests_per_minute - baseline

# Detect anomalies using 3 * std threshold
threshold = residual.std() * 3
is_anomaly = residual.abs() > threshold

The full script also parses the log file, calculates error rates, generates plots, saves them to files, and prints the detected DDoS time intervals.

Reproducibility

To reproduce this analysis:

1. Place the following files in the same folder:

ddos_detection.py

zurab_tabatadze_49273_server.log

2. Run the script:
python ddos_detection.py

3. The script will:

Parse the log file

Perform regression-based analysis

Detect DDoS intervals

Generate and save the plots:

images/req_per_min.png

images/residuals.png

images/error_rate.png

Conclusion

By using regression-style baseline modeling and residual analysis, abnormal traffic behavior was detected in the web server log file. The time interval:

2024-03-22 18:41:00+0400 – 2024-03-22 18:42:00+0400

was identified as a DDoS attack period due to extremely high request rates compared to normal traffic. This demonstrates that regression-based analysis is an effective method for detecting DDoS attacks in log data.