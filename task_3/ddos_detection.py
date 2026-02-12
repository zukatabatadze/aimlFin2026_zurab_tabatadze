import pandas as pd
import matplotlib.pyplot as plt

# --- Parse Log File ---
log_file_path = 'zurab_tabatadze_49273_server.log'

# Define a regex pattern to extract IP, Timestamp, Request, Status, and Size.
log_pattern = r'^(\S+) \S+ \S+ \[(?P<Timestamp>[^\]]+)\] "(?P<Request>[^"]+)" (?P<Status>\d{3}) (?P<Size>\d+|-)'

with open(log_file_path, 'r') as f:
    log_data = f.read()

log_df = pd.Series(log_data.strip().split('\n')).str.extract(log_pattern)
log_df = log_df.rename(columns={0: 'IP'})
log_df['Timestamp'] = pd.to_datetime(log_df['Timestamp'], format="%Y-%m-%d %H:%M:%S%z", errors='coerce')
log_df['Status'] = pd.to_numeric(log_df['Status'], errors='coerce')
log_df['Size'] = pd.to_numeric(log_df['Size'].replace('-', '0'), errors='coerce')

print("Log file parsed and loaded into DataFrame successfully.")
print("DataFrame head:")
print(log_df.head())
print("\nDataFrame info:")
print(log_df.info())

# --- Aggregate Data ---
log_df = log_df.set_index('Timestamp')
log_df_cleaned = log_df

requests_per_minute = log_df_cleaned.resample('T').size().rename('requests_per_minute')
unique_ips_per_minute = log_df_cleaned.resample('T')['IP'].nunique().rename('unique_ips_per_minute')
error_requests = log_df_cleaned[(log_df_cleaned['Status'] >= 400) & (log_df_cleaned['Status'] < 600)]
errors_per_minute = error_requests.resample('T').size().rename('errors_per_minute')

error_rate = (errors_per_minute / requests_per_minute * 100).fillna(0)
error_rate = error_rate.clip(upper=100).rename('error_rate')

df_agg = pd.concat([
    requests_per_minute,
    unique_ips_per_minute,
    error_rate
], axis=1).fillna(0)

print("\nAggregated data by minute successfully.")
print("DataFrame df_agg head:")
print(df_agg.head())
print("\nDataFrame df_agg info:")
print(df_agg.info())

# --- Model Normal Baseline and Detect Anomalies ---
df_agg['baseline'] = df_agg['requests_per_minute'].rolling(window=20, center=True, min_periods=1).mean()
df_agg['residual'] = df_agg['requests_per_minute'] - df_agg['baseline']

std_residual = df_agg['residual'].std()
anomaly_threshold = std_residual * 3
df_agg['is_anomaly'] = df_agg['residual'].abs() > anomaly_threshold

print(f"\nStandard deviation of residuals: {std_residual:.2f}")
print(f"Anomaly detection threshold: {anomaly_threshold:.2f}")
print("Anomalies identified successfully.")

# --- Merge DDoS Intervals ---
anomalous_minutes = df_agg[df_agg['is_anomaly']].index.tolist()
ddos_intervals = []

for timestamp in anomalous_minutes:
    if not ddos_intervals:
        ddos_intervals.append([timestamp, timestamp])
    else:
        last_interval_end = ddos_intervals[-1][1]
        time_difference = (timestamp - last_interval_end).total_seconds() / 60

        if time_difference <= 2:
            ddos_intervals[-1][1] = timestamp
        else:
            ddos_intervals.append([timestamp, timestamp])

formatted_intervals = []
for start, end in ddos_intervals:
    formatted_intervals.append(f"{start.strftime('%Y-%m-%d %H:%M:%S%z')} - {end.strftime('%Y-%m-%d %H:%M:%S%z')}")

print("\nIdentified DDoS attack intervals:")
for interval in formatted_intervals:
    print(interval)

# --- Generate Visualizations ---
fig, axes = plt.subplots(3, 1, figsize=(15, 18), sharex=True)

# Plot 1: Requests per minute with baseline and anomalies
axes[0].plot(df_agg.index, df_agg['requests_per_minute'], label='Requests Per Minute', color='skyblue')
axes[0].plot(df_agg.index, df_agg['baseline'], label='Baseline (20-min rolling mean)', color='orange', linestyle='--')
anomaly_points = df_agg[df_agg['is_anomaly']]
axes[0].scatter(anomaly_points.index, anomaly_points['requests_per_minute'], color='red', label='Anomalous Minutes', zorder=5)
axes[0].set_title('Requests Per Minute with Baseline and Anomalies')
axes[0].set_ylabel('Requests Per Minute')
axes[0].legend()
axes[0].grid(True)

# Plot 2: Residuals with anomaly threshold
axes[1].plot(df_agg.index, df_agg['residual'], label='Residual', color='green')
axes[1].axhline(y=anomaly_threshold, color='red', linestyle=':', label='Anomaly Threshold (3 Std Dev)')
axes[1].axhline(y=-anomaly_threshold, color='red', linestyle=':', label='-Anomaly Threshold (3 Std Dev)')
axes[1].set_title('Residuals and Anomaly Threshold')
axes[1].set_ylabel('Residuals')
axes[1].legend()
axes[1].grid(True)

# Plot 3: Error rate percentage over time
axes[2].plot(df_agg.index, df_agg['error_rate'], label='Error Rate (%)', color='purple')
axes[2].set_title('Error Rate Percentage Over Time')
axes[2].set_xlabel('Timestamp')
axes[2].set_ylabel('Error Rate (%)')
axes[2].legend()
axes[2].grid(True)

plt.tight_layout()
plt.show()
print("\nPlots generated successfully.")

# --- Print Analysis Summary ---
print("\n--- Analysis Summary ---")

start_time = df_agg.index.min()
end_time = df_agg.index.max()
print(f"Total time range of log file: {start_time.strftime('%Y-%m-%d %H:%M:%S%z')} - {end_time.strftime('%Y-%m-%d %H:%M:%S%z')}")

total_lines_processed = len(log_df)
print(f"Total number of lines processed: {total_lines_processed}")

print("\nIdentified DDoS Attack Intervals:")
if formatted_intervals:
    for interval in formatted_intervals:
        print(interval)
else:
    print("No DDoS attack intervals identified.")

top_10_requests = df_agg.sort_values(by='requests_per_minute', ascending=False).head(10)
print("\nTop 10 minutes with highest request counts:")
for index, row in top_10_requests.iterrows():
    print(f"  {index.strftime('%Y-%m-%d %H:%M:%S%z')}: {row['requests_per_minute']} requests")

# --- Save Plots ---
plt.figure(figsize=(15, 6))
plt.plot(df_agg.index, df_agg['requests_per_minute'], label='Requests Per Minute', color='skyblue')
plt.plot(df_agg.index, df_agg['baseline'], label='Baseline (20-min rolling mean)', color='orange', linestyle='--')
anomaly_points = df_agg[df_agg['is_anomaly']]
plt.scatter(anomaly_points.index, anomaly_points['requests_per_minute'], color='red', label='Anomalous Minutes', zorder=5)
plt.title('Requests Per Minute with Baseline and Anomalies')
plt.xlabel('Timestamp')
plt.ylabel('Requests Per Minute')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('req_per_min.png')
print("Saved 'req_per_min.png'")

plt.figure(figsize=(15, 6))
plt.plot(df_agg.index, df_agg['residual'], label='Residual', color='green')
plt.axhline(y=anomaly_threshold, color='red', linestyle=':', label='Anomaly Threshold (3 Std Dev)')
plt.axhline(y=-anomaly_threshold, color='red', linestyle=':', label='-Anomaly Threshold (3 Std Dev)')
plt.title('Residuals and Anomaly Threshold')
plt.xlabel('Timestamp')
plt.ylabel('Residuals')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('residuals.png')
print("Saved 'residuals.png'")

plt.figure(figsize=(15, 6))
plt.plot(df_agg.index, df_agg['error_rate'], label='Error Rate (%)', color='purple')
plt.title('Error Rate Percentage Over Time')
plt.xlabel('Timestamp')
plt.ylabel('Error Rate (%)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('error_rate.png')
print("Saved 'error_rate.png'")
