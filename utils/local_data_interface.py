import os 
import pandas as pd
import yfinance as yf
from datetime import datetime
from fredapi import Fred
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from assets.api_credentials import FRED_API_KEY

LOCAL_DATA_DIR = r"D:\personal_docs_from_epitel_pc\other_data\fin_data"

def get_all_stock_lists() -> list:
    stock_list_dir = os.path.join(LOCAL_DATA_DIR, 'stock_lists')
    return [x.split('.')[0] for x in os.listdir(stock_list_dir) if x.endswith('.csv')]

def get_stock_list(list_name: str) -> pd.DataFrame:
    if not list_name.endswith('.csv'):
        list_name = list_name + '.csv'
    stock_list_dir = os.path.join(LOCAL_DATA_DIR, 'stock_lists')
    if list_name not in os.listdir(stock_list_dir):
        raise FileNotFoundError(f'{list_name} not found in {stock_list_dir}')
    return pd.read_csv(os.path.join(stock_list_dir, list_name))['symbol'].tolist()

def get_sp500_by_date(date: str) -> pd.DataFrame:
    # data file obtained from  https://github.com/fja05680/sp500/tree/master
    sp500_by_date_df = pd.read_csv(os.path.join(LOCAL_DATA_DIR, 'S&P 500 Historical Components & Changes(12-10-2024).csv'))
    sp500_by_date_df ['date'] = pd.to_datetime(sp500_by_date_df['date'])
    #find closest match to date
    sp500_by_date_df['date_diff'] = (sp500_by_date_df['date'] - pd.to_datetime(date)).abs()
    closest_date = sp500_by_date_df.loc[sp500_by_date_df['date_diff'].idxmin()]['date']
    return sp500_by_date_df.loc[sp500_by_date_df['date'] == closest_date]['tickers'].values[0].split(',')

def get_local_ticker(symbol: str, start_date: str, interval: str, end_date:str = None) -> pd.DataFrame:
    symbol = symbol.lower() # make lower case
    stock_data_dir = os.path.join(LOCAL_DATA_DIR, 'stock_OHLC')
    if not symbol.endswith('.csv'):
        symbol = symbol + '.csv'
    if interval not in os.listdir(stock_data_dir):
        #create folder
        os.mkdir(os.path.join(stock_data_dir, interval))
    if symbol not in os.listdir(os.path.join(stock_data_dir, interval)):
        raise FileNotFoundError(f'{symbol} not found in {stock_data_dir}')
    if end_date is None:
        end_date = pd.to_datetime('today')
    stock_df = pd.read_csv(os.path.join(stock_data_dir, interval, symbol))
    #convert to date
    stock_df['date'] = pd.to_datetime(stock_df['date'])
    stock_df = stock_df.loc[(stock_df['date'] >= pd.to_datetime(start_date)) & (stock_df['date'] <= pd.to_datetime(end_date))]
    stock_df.set_index('date', inplace=True) # convert column "date" to index
    return stock_df

def store_local_ticker(symbol: str, data: pd.DataFrame, interval: str):
    symbol = symbol.lower() # make lower case
    stock_data_dir = os.path.join(LOCAL_DATA_DIR, 'stock_OHLC')
    if not symbol.endswith('.csv'):
        symbol = symbol + '.csv'
    if interval not in os.listdir(stock_data_dir):
        #create folder
        os.mkdir(os.path.join(stock_data_dir, interval))
    data.to_csv(os.path.join(stock_data_dir, interval, symbol), index=True)

def get_fred_series(symbol: str, start_date: str, end_date: str = None) -> pd.DataFrame:
    '''
    Retrieves FRED data series from local cache if available, otherwise fetches from FRED API.
    Caches the data in the LOCAL_DATA_DIR/fred directory.
    Returns a DataFrame with a 'close' column and date index.
    '''
    if end_date is None:
        end_date = (pd.to_datetime('today') - pd.Timedelta(days=1)).date()
    
    symbol_lower = symbol.lower()
    fred_data_dir = os.path.join(LOCAL_DATA_DIR, 'fred')
    
    # Create fred directory if it doesn't exist
    if not os.path.exists(fred_data_dir):
        os.makedirs(fred_data_dir)
    
    symbol_file = symbol_lower + '.csv' if not symbol_lower.endswith('.csv') else symbol_lower
    symbol_path = os.path.join(fred_data_dir, symbol_file)
    
    # Try to load from cache
    try:
        if os.path.exists(symbol_path):
            cached_df = pd.read_csv(symbol_path)
            cached_df['date'] = pd.to_datetime(cached_df['date'])
            cached_df.set_index('date', inplace=True)
            
            # Filter to requested date range
            cached_df = cached_df.loc[(cached_df.index >= pd.to_datetime(start_date)) & 
                                      (cached_df.index <= pd.to_datetime(end_date))]
            
            if not cached_df.empty:
                # Check if we need to fetch additional data
                fetch_start = None
                fetch_end = None
                
                if cached_df.index[0].date() > pd.to_datetime(start_date).date():
                    fetch_start = pd.to_datetime(start_date)
                    fetch_end = cached_df.index[0] - pd.Timedelta(days=1)
                
                if cached_df.index[-1].date() < pd.to_datetime(end_date).date():
                    if fetch_start is None:
                        fetch_start = cached_df.index[-1] + pd.Timedelta(days=1)
                    fetch_end = pd.to_datetime(end_date)
                
                # Fetch missing data if needed
                if fetch_start is not None:
                    fred = Fred(api_key=FRED_API_KEY)
                    new_data = fred.get_series(symbol, observation_start=fetch_start.strftime('%Y-%m-%d'), 
                                               observation_end=fetch_end.strftime('%Y-%m-%d'))
                    if not new_data.empty:
                        new_df = pd.DataFrame({'close': new_data})
                        new_df.index.name = 'date'
                        
                        # Merge with cached data
                        cached_df = pd.concat([cached_df, new_df]).sort_index()
                        cached_df = cached_df[~cached_df.index.duplicated(keep='last')]
                        
                        # Save updated cache
                        cached_df.to_csv(symbol_path)
                
                return cached_df
    except (FileNotFoundError, pd.errors.EmptyDataError):
        pass
    
    # Fetch from FRED API
    print(f"Fetching {symbol} from FRED API...")
    fred = Fred(api_key=FRED_API_KEY)
    fred_data = fred.get_series(symbol, observation_start=pd.to_datetime(start_date).strftime('%Y-%m-%d'),
                                observation_end=pd.to_datetime(end_date).strftime('%Y-%m-%d'))
    
    if fred_data.empty:
        raise ValueError(f"No data found for symbol {symbol} on FRED")
    
    # Convert to DataFrame
    fred_df = pd.DataFrame({'close': fred_data})
    fred_df.index.name = 'date'
    
    # Cache the data
    fred_df.to_csv(symbol_path)
    print(f"Successfully retrieved and cached {len(fred_df)} records from FRED API for {symbol}")
    
    return fred_df

def fetch_ticker_data(symbol: str, start_date: str, end_date: str, interval: str) -> pd.DataFrame:
    '''
    Fetches ticker data from source.
    Returns a DataFrame with OHLCV columns and date index.
    Seperating this out in case I want to add more sources to search in the future. 
    '''
    stock_df = yf.download(symbol, start=start_date, end=end_date, interval=interval, progress=False)
    return stock_df
    
def get_ticker(symbol: str, start_date: str, interval: str, end_date:str = None) -> pd.DataFrame:
    '''
    Retrieves stock data from local data directory if available
    Any data not available locally will be retrieved from the internet
    both start and end date are inclusive
    '''
    if end_date is None:
        end_date = (pd.to_datetime('today') - pd.Timedelta(days=1)).date()
    try: 
        stock_df = get_local_ticker(symbol, start_date, interval, end_date)
        # check if empty
        if stock_df.empty:
            raise FileNotFoundError
        # Retrieve any missing data
        mod_flag = 0
        # if the last date in the cached data is before the end date requested, get missing data
        if stock_df.index[-1].date() < pd.to_datetime(end_date).date():
            missing_data = fetch_ticker_data(symbol, start_date=(stock_df.index[-1]+pd.Timedelta(days=1)).strftime('%Y-%m-%d'), end_date=(pd.to_datetime(end_date)+pd.Timedelta(days=1)).strftime('%Y-%m-%d'), interval=interval) #adding one day to end date to make it inclusive, since yfinance end date is exclusive
            if not missing_data.empty:
                missing_data.index = pd.to_datetime(missing_data.index)
                if isinstance(missing_data.columns, pd.MultiIndex):
                    missing_data.columns = missing_data.columns.get_level_values(0)
                missing_data.columns = [col.lower() if isinstance(col, str) else col for col in missing_data.columns]
                missing_data.index.name = missing_data.index.name.lower() if isinstance(missing_data.index.name, str) else missing_data.index.name
                stock_df = pd.concat([stock_df, missing_data])
                mod_flag = 1
        # if the first date in the cached data is after the start date requested, get missing data
        if stock_df.index[0].date() > pd.to_datetime(start_date).date():
            missing_data = fetch_ticker_data(symbol, start_date=pd.to_datetime(start_date).strftime('%Y-%m-%d'), end_date=stock_df.index[0].strftime('%Y-%m-%d'), interval=interval)
            if not missing_data.empty:
                missing_data.index = pd.to_datetime(missing_data.index)
                if isinstance(missing_data.columns, pd.MultiIndex):
                    missing_data.columns = missing_data.columns.get_level_values(0)
                missing_data.columns = [col.lower() if isinstance(col, str) else col for col in missing_data.columns]
                missing_data.index.name = missing_data.index.name.lower() if isinstance(missing_data.index.name, str) else missing_data.index.name
                stock_df = pd.concat([missing_data, stock_df])
                mod_flag = 1
        if mod_flag == 1:
            store_local_ticker(symbol, stock_df, interval)
        return stock_df
    except FileNotFoundError:
        #get data from internet
        stock_df = fetch_ticker_data(symbol, start_date=pd.to_datetime(start_date).strftime('%Y-%m-%d'), end_date=(pd.to_datetime(end_date)+pd.Timedelta(days=1)).strftime('%Y-%m-%d'), interval=interval) #adding one day to end date to make it inclusive, since yfinance end date is exclusive
        
        if stock_df.empty:
            raise ValueError(f"No data found for symbol {symbol} on yfinance or FRED")
        
        stock_df.index = pd.to_datetime(stock_df.index)
        if isinstance(stock_df.columns, pd.MultiIndex):
            stock_df.columns = stock_df.columns.get_level_values(0)
        stock_df.columns = [col.lower() if isinstance(col, str) else col for col in stock_df.columns]
        stock_df.index.name = stock_df.index.name.lower() if isinstance(stock_df.index.name, str) else stock_df.index.name
        store_local_ticker(symbol, stock_df, interval)
        return stock_df