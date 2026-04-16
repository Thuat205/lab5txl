import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

# ==========================================
# BÀI 1: DOANH THU SIÊU THỊ
# ==========================================
print("--- Đang xử lý Bài 1 ---")
# Giả sử bạn có file doanh_thu.csv, nếu chưa có mình tạo dữ liệu mẫu để chạy:
data1 = {
    'Date': ['2026-01-01', '2026-01-02', '2026-01-03', '2026-01-04', '2026-01-05'],
    'Revenue': [100, 150, None, 200, 180]
}
df1 = pd.DataFrame(data1)

# Chuyển cột ngày về datetime và đặt làm index
df1['Date'] = pd.to_datetime(df1['Date'])
df1.set_index('Date', inplace=True)

# Điền giá trị thiếu (Forward Fill)
df1['Revenue'] = df1['Revenue'].ffill()

# Tạo đặc trưng
df1['Year'] = df1.index.year
df1['Month'] = df1.index.month
df1['Is_Weekend'] = df1.index.dayofweek >= 5

# Vẽ biểu đồ (Resample theo tuần 'W' hoặc tháng 'M')
df1['Revenue'].resample('D').sum().plot(title='Doanh thu theo ngay')
plt.show()


# ==========================================
# BÀI 2: LƯU LƯỢNG TRUY CẬP WEBSITE
# ==========================================
print("--- Đang xử lý Bài 2 ---")
# Tạo dữ liệu mẫu theo giờ
data2 = {
    'Time': pd.date_range(start='2026-04-01', periods=10, freq='h'),
    'Traffic': [50, 40, None, 30, 60, 100, 120, None, 80, 70]
}
df2 = pd.DataFrame(data2).set_index('Time')

# Xử lý dữ liệu thiếu bằng nội suy tuyến tính (Linear Interpolation)
df2['Traffic'] = df2['Traffic'].interpolate(method='linear')

# Đặc trưng giờ và ngày
df2['Hour'] = df2.index.hour
df2['DayOfWeek'] = df2.index.dayofweek

# Vẽ biểu đồ lưu lượng
df2['Traffic'].plot(kind='line', title='Luu luong truy cap theo gio')
plt.show()


# ==========================================
# BÀI 3: GIÁ CỔ PHIẾU
# ==========================================
print("--- Đang xử lý Bài 3 ---")
data3 = {
    'Date': pd.date_range(start='2026-01-01', periods=40, freq='D'),
    'Close': [100 + i for i in range(40)] # Giả lập giá tăng dần
}
df3 = pd.DataFrame(data3).set_index('Date')

# Điền missing values (cho ngày nghỉ)
df3['Close'] = df3['Close'].ffill()

# Tính Rolling Mean 7 ngày và 30 ngày
df3['MA7'] = df3['Close'].rolling(window=7).mean()
df3['MA30'] = df3['Close'].rolling(window=30).mean()

# Vẽ biểu đồ giá và trend
df3[['Close', 'MA7', 'MA30']].plot(title='Gia co phieu va Xu huong (MA)')
plt.show()


# ==========================================
# BÀI 4: SẢN XUẤT CÔNG NGHIỆP
# ==========================================
print("--- Đang xử lý Bài 4 ---")
# Tạo dữ liệu mẫu theo quý (4 quý/năm * 3 năm = 12 dòng)
data4 = {
    'Quarter': pd.date_range(start='2023-01-01', periods=12, freq='QE'),
    'Production': [10, 15, 12, 20, 14, 19, 16, 25, 18, 24, 21, 30]
}
df4 = pd.DataFrame(data4).set_index('Quarter')

# Phân rã chuỗi thời gian (Decomposition)
# period=4 vì đây là dữ liệu theo quý
result = seasonal_decompose(df4['Production'], model='additive', period=4)

# Vẽ biểu đồ 4 thành phần
result.plot()
plt.suptitle('Phan ra chuoi thoi gian - San xuat', fontsize=10)
plt.show()