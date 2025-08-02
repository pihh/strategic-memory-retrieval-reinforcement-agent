import numpy as np
import pandas as pd
import gymnasium as gym
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from gymnasium import spaces

from src.system import SeedManager
import joblib


SCALED_FEATURES = ["open","close","low","high","volume"]
SCALED_FEATURES.sort()

class StrategicTradingEnv(gym.Env):
    def __init__(
        self,
        phase: int                 = 2 ,
        online:bool                = False,
        meta_lookback              = 100 ,
        episode_length             = 60,
        target_date                = '2025-01-01',
        reference_df: pd.DataFrame = None
    ):
        super().__init__()

        self._step_idx       = 0
        self._phase          = phase
        self.meta_lookback   = meta_lookback
        self.episode_length  = episode_length
        self.target_date     = target_date
        self.reference_df    = reference_df
        self.online          = online
        self.scaled_features = SCALED_FEATURES
        self.ticker_idx      = 0
        self._cache          = {}
        self.learning        = False 
        self._cache_path     = f"live_env_{phase}_{target_date}_{meta_lookback}_{episode_length}__"

    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed if seed is not None else SeedManager.get_seed())
        self.ticker = self.tickers[self.ticker_idx % len(self.tickers)]
        if self.learning :
            if self.ticker_idx % len(self.tickers) ==0:
                np.random.shuffle(self.tickers)
        self.ticker_idx +=1
        self.episode_reward = 0
        self._step_idx = 0
        
        self.wallet = 1.0
        self.position = 0
        self.holding_price = 0.0
        
        self.time_in_position = 0
    
        self.oracle_position = 0
        self.oracle_wallet = 1.0
        self.oracle_holding_price = 0.0
        self.anti_oracle_position = 0
        self.anti_oracle_wallet = 1.0
        self.anti_oracle_holding_price = 0.0
    
        self.wallet_history = [1.0]
        self.market_history = [1.0]
        self.oracle_history = [1.0]
        self.anti_oracle_history = [1.0]
        self.episode_oracle_actions = []
        self.episode_oracle_rewards = []
        self.episode_static_obs     = []
        
        try:
           
            loaded = joblib.load(f"{self._cache_path}__{self.ticker}.pkl")
            self._cache[self.ticker] = loaded
        except:
            print('fuck ',self.ticker)
            pass
            
        if self.ticker in self._cache:
            self.df = self._cache[self.ticker]['df']
            self.scaler = self._cache[self.ticker]['scaler']
            self.episode_oracle_actions = self._cache[self.ticker]["oracle_actions"]
            self.episode_oracle_rewards  =  self._cache[self.ticker]["oracle_rewards"]
        else:
            
            self.df = self.full_df[self.full_df['symbol'] == self.ticker]
            self.df = self.df[self.df['date'] <= self.episode_start_date]
            
            self.scaler = StandardScaler().fit(self.reference_df[self.reference_df['symbol'] == self.ticker][self.scaled_features])
            if self.online:
                self.df = self.full_df[self.full_df['symbol'] == self.ticker]
                self.df = self.df[self.df['date'] <= self.episode_start_date]

      
        static_obs = self._get_static_obs()
        self.episode_static_obs.append(static_obs)
        self.market_value = self.df.iloc[self.step_idx]['close']
        self.current_market_value = self.df.iloc[self.step_idx]['close']
        obs = self._get_obs()
        
        
        self.episode_history = []
        info=dict(
            phase=self.phase,
            online=self.online,
            date = self.df.iloc[self.step_idx].date,
            price=self.df.iloc[self.step_idx].close,
        )

        self._update_obs_shape()
       
        return obs, info

    def live_step(self,action,ohlcv_df,news_df,sentiment_df):
        
        self.inject_step(ohlcv_df,news_df,sentiment_df)
        
        self.df = self.full_df[self.full_df['symbol']==self.ticker].copy()
        #self.df = self._merge_news(self.df)
        return self.step(action)
            
    def step(self, action):
        current_step = self.step_idx
        current_row = self.df.iloc[current_step]
        next_row = self.df.iloc[current_step + 1]

        current_date = current_row.date.strftime('%Y-%m-%d')
        current_price = current_row['close']
        next_price = next_row['close']
    
        # === Update static observation first (use current row)
        self._step_idx += 1
        static_obs = self._get_static_obs()
        self.episode_static_obs.append(static_obs)
    
        # === Oracle reward (based on oracle correctness)
        if len(self.episode_oracle_actions)>0:
            oracle_action = self.episode_oracle_actions[self._step_idx-1]
            oracle_reward = self.episode_oracle_rewards[self._step_idx-1]
        else:
            oracle_action = int(next_price >= current_price)
            oracle_reward = abs(next_price / current_price - 1)
    
        # === Oracle update (based on oracle's own position, not ours)
        self.oracle_position, self.oracle_wallet, rolling_oracle, self.oracle_holding_price = self.patched_process_action(
            self.oracle_position, oracle_action,
            self.oracle_wallet, self.oracle_holding_price,
            current_price, next_price
        )
        self.oracle_history.append(rolling_oracle)
    
        self.anti_oracle_position, self.anti_oracle_wallet, rolling_anti, self.anti_oracle_holding_price = self.patched_process_action(
            self.anti_oracle_position, 1 - oracle_action,
            self.anti_oracle_wallet, self.anti_oracle_holding_price,
            current_price, next_price
        )
        self.anti_oracle_history.append(rolling_anti)
    
        # === Agent update
        self.position, self.wallet, rolling_wallet, self.holding_price = self.patched_process_action(
            self.position, action,
            self.wallet, self.holding_price,
            current_price, next_price
        )
        self.wallet_history.append(rolling_wallet)
    
        # === Market
        self.market_history.append(next_price / self.market_value)
        self.current_market_value = next_price  # ← 🔧 FIX: update for future consistency
    
        reward = oracle_reward if action == oracle_action else -oracle_reward
        done = self._step_idx >= self.episode_length
        info = {}
    
        self.episode_history.append(dict(
            phase=self.phase,
            ticker=self.ticker,
            date=current_date,
            step_id=current_step - self.meta_lookback - 1,
            action=action,
            oracle_action=oracle_action,
            oracle_reward=oracle_reward,
            wallet=self.wallet,
            price=current_price,
            next_price=next_price,
            reward=reward,
            static_obs = static_obs
        ))
        if done:
            if not self.ticker in self._cache:
                oracle_actions = [x['oracle_action'] for x in self.episode_history]
                oracle_rewards = np.array([x['oracle_reward'] for x in self.episode_history])
                static_obs = np.array([x['static_obs'] for x in self.episode_history])
                episode_rewards = oracle_rewards/np.sum(oracle_rewards)
                self._cache[self.ticker]= {
                    "df":self.df, 
                    "scaler":self.scaler, 
                    "static_obs":static_obs,
                    "oracle_actions":oracle_actions,
                    "oracle_rewards":episode_rewards,
                    "ticker":self.ticker,
                    "phase":self.phase
                }
                joblib.dump(self._cache[self.ticker], f"{self._cache_path}__{self.ticker}.pkl")


        return self._get_obs(), reward, done, False, info

    def get_episode_metadata(self):
        return self._cache[self.ticker]
        
    # Patch the _process_action method to ensure oracle/anti_oracle only increase or stay flat
    def patched_process_action(self,position, action, wallet, holding_price, current_price, next_price):
        """
        Correct wallet update logic: ensures that oracle wallets never decrease.
        - If buying: set holding price.
        - If holding: unrealized gain only (wallet untouched).
        - If selling: realize profit, wallet increases.
        """
        realized_wallet = wallet  # For appending to wallet history
        new_wallet = wallet
        new_position = position
        new_holding_price = holding_price
    
        if position == 1:  # In position
            if action == 0:
                # Sell — realize gain
                realized_wallet = wallet * (current_price / holding_price)
                new_wallet = realized_wallet
                new_position = 0
                new_holding_price = 0.0
            else:
                # Hold — keep wallet , use previous holding price
                pass
        else:
            if action == 1:
                # Buy — enter position
                new_holding_price = current_price
                new_position = 1
            else:
                # Do nothing — stay in cash
                pass
    
        # After this, if in position, unrealized gain is computed externally
        if new_position == 1:
            rolling_wallet = new_wallet * (next_price / new_holding_price)
        else:
            rolling_wallet = new_wallet
    
        return new_position, new_wallet, rolling_wallet, new_holding_price


    def render(self):
        pass

    def _get_static_obs(self):
   
        i = self.step_idx
        row = self.df.iloc[i]
        prev_row = self.df.iloc[i - 1]
        past_df = self.df.iloc[i - self.meta_lookback:i]
  
        ohlcv_input = pd.DataFrame([row[self.scaled_features]])
        ohlcv_scaled = self.scaler.transform(ohlcv_input)[0]
        weekday = pd.to_datetime(row['date']).weekday()
        days_until_rest = max(0, 4 - weekday)

        price_change = row['close'] / prev_row['close']
        overnight_price_change = row['open'] / prev_row['close']
        volume_change = row['volume'] / prev_row['volume']
        sharpe = past_df['close'].pct_change().mean() / (past_df['close'].pct_change().std() + 1e-8)

        hist_price = np.histogram(past_df['close'], bins=10, density=True)[0]
        hist_vol = np.histogram(past_df['volume'], bins=10, density=True)[0]
        hist_news = np.histogram(past_df['news_volume'], bins=10, density=True)[0]
        entropy_price = -np.sum(hist_price * np.log1p(hist_price + 1e-8))
        entropy_volume = -np.sum(hist_vol * np.log1p(hist_vol + 1e-8))
        entropy_news = -np.sum(hist_news * np.log1p(hist_news + 1e-8))
        rolling_vol = past_df['close'].pct_change().rolling(window=10).std().iloc[-1]
        volatility_volume = past_df['volume'].pct_change().rolling(window=10).std().iloc[-1]
        intraday_range = (row['high'] - row['low']) / (row['close'] + 1e-8)
        static_obs = np.array([
            #row.date,
            *ohlcv_scaled,
            days_until_rest,
            price_change,
            overnight_price_change,
            volume_change,
            rolling_vol,
            volatility_volume,
            intraday_range,
                    row['prob_positive'],
                    row['prob_neutral'],
                    row['prob_negative'],
                    row['confidence'],
            sharpe,
            entropy_price,
            entropy_volume,
            entropy_news
        ]
                             , dtype=np.float32
                             )
   
        return static_obs
    
    def _update_obs_shape(self):
        """
        Sets the observation and action space based on current feature size.
        """
        obs = self._get_obs()
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs.shape[0],), dtype=np.float32)
        self.action_space = spaces.Discrete(2)

    def _get_obs(self):
        
        static = self.episode_static_obs[self._step_idx ]
        current_row = self.df.iloc[self.step_idx]  # ← now aligned with latest injected
        
        profit_if_sell = (current_row['close'] / self.holding_price - 1) if self.position == 1 else 0
        internal = np.array([self.time_in_position, self.position, profit_if_sell], dtype=np.float32)
        return np.concatenate([
            #[current_row.date],
                               static, internal])
            
    # HELPERS 
    def inject_step(self, ohlcv_df,news_df,sentiment_df):
        try:
            self.news_df = news_df
            self.sentiment_df = sentiment_df
            self._prepare_news()
            placeholder_df = self.full_df.copy()
            ohlcv_df = self._merge_news(ohlcv_df)
            last_date = placeholder_df.date.max().strftime('%Y-%m-%d')
            
            next_date = get_date_str(ohlcv_df[ohlcv_df['date']>last_date].iloc[0])
            next_row = ohlcv_df[ohlcv_df['date'] == next_date]
            already_exists = ((self.full_df['date'] == next_date) & (self.full_df['symbol'] == next_row.iloc[0]['symbol'])).any()
            
            if not already_exists:
                
                self.full_df = pd.concat([self.full_df, next_row], ignore_index=True)
            #self.full_df = pd.concat([self.full_df,ohlcv_df[ohlcv_df['date']==next_date]])
      
        except Exception as e:
            print('[inject_step]',e)
        
        
    def _prepare_news(self):
        """
        Aligns sentiment with ticker-date combinations.
        """
        if self.news_df is None or self.sentiment_df is None:
            self.news_features = None
            return

        news = self.news_df.copy()
        sent = self.sentiment_df.copy()

        news['original_date'] = pd.to_datetime(news['original_date'])
        news['adjusted_date'] = pd.to_datetime(news['adjusted_date'])
        news['adjusted_date'] = news['adjusted_date'].fillna(news['original_date'] + pd.Timedelta(days=1))

        sent = sent.merge(news[['id', 'ticker', 'adjusted_date']], left_on='news_id', right_on='id')
        sent = sent.groupby(['ticker', 'adjusted_date']).agg({
            'prob_positive': 'mean',
            'prob_neutral': 'mean',
            'prob_negative': 'mean',
            'confidence': 'mean',
            'news_id': 'count'
        }).rename(columns={'news_id': 'news_volume'}).reset_index()

        sent.rename(columns={'ticker': 'symbol', 'adjusted_date': 'date'}, inplace=True)
        sent['date'] = pd.to_datetime(sent['date'])
        self.news_features = sent

    def _merge_news(self, df):
        """
        Adds sentiment features to the given dataframe.
        """
        if self.news_features is None:
            for col in ['news_volume', 'prob_positive', 'prob_neutral', 'prob_negative', 'confidence']:
                df[col] = 0.0
            return df

        df = df.merge(self.news_features, how='left', on=['symbol', 'date'])
        df.fillna(0.0, inplace=True)
        return df

    def set_starting_point(self,ohlcv_df,news_df,sentiment_df):
        starting_point            = get_starting_point(ohlcv_df,news_df,sentiment_df, self.target_date,self.phase,self.episode_length,self.meta_lookback)
        self.full_df              = starting_point['df']
        self.news_df              = starting_point['news_df']
        self.sentiment_df         = starting_point['sentiment_df']
        self.target_date          = starting_point['target_date']
        self.lookback_start_date  = starting_point['lookback_start_date']
        self.lookback_end_date    = starting_point['lookback_end_date']
        self.episode_start_date   = starting_point['episode_start_date']
        self.tickers = ohlcv_df.symbol.unique()
        self._prepare_news()
        self.full_df = self._merge_news(self.full_df)
        #self.ticker_idx = 0
        if self.phase == 2:
            self.reference_df = self.full_df

    def plot_last_run(self):
        # Sample DataFrame structure (replace with your actual data)
        wallet = np.array(self.wallet_history)
        market = np.array(self.market_history)
        oracle = np.array(self.oracle_history)
        anti = np.array(self.anti_oracle_history)
        
        dx = 1
        
        def area_between(a, b):
            return np.trapz(a - b, dx=dx)
        
        A = area_between(wallet, market)
        B = area_between(oracle, market)
        C = area_between(anti, market)
        
        # Normalize
        denominator = B - C
        if denominator == 0:
            efficiency = 0.0  # Avoid div-by-zero; could also set to None or NaN
        else:
            efficiency = 100 * (A - C) / denominator
        
        #print(f"Strategic Efficiency Score: {efficiency:.2f}")


        symbol =self.df.iloc[0]['symbol']
        start_date=self.episode_history[0]["date"]
        end_date=self.episode_history[-1]["date"]
        #title = f"Performance for {symbol}"
        title =  f"<b>Performance Tracking</b><br><span style='font-size:14px;color:gray;'>{symbol} | {start_date} → {end_date}</span><br><span style='font-size:14px;'>Agent Efficiency{efficiency:.2f}% </span>"
        df = pd.DataFrame({
            "step": list(range(len(self.market_history))),
            "market":self.market_history,
            "wallet": self.wallet_history,
            "oracle": self.oracle_history  ,
            "anti": self.anti_oracle_history,
        })
        
        fig = go.Figure()
        
        # Oracle line
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['oracle'],
            name='oracle',
            line=dict(color='blue'),
            mode='lines'
        ))
        
        # Anti-oracle line (below oracle)
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['anti'],
            name='anti',
            line=dict(color='blue'),
            fill='tonexty',  # fills area between this trace and previous (oracle)
            opacity=0.05,
            mode='lines'
        ))
        
        # Market (white line)
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['market'],
            name='market',
            line=dict(color='white'),
            mode='lines'
        ))
        
        # Wallet (red or orange)
        fig.add_trace(go.Scatter(
            x=df.index,
            y=df['wallet'],
            name='wallet',
            line=dict(color='orange'),
            mode='lines'
        ))
        
        # Layout styling
        fig.update_layout(
            title=dict(
                text=title,
                x=0.5,
                xanchor='center'
            ),
            
            xaxis_title="Step",
            yaxis_title="Relative Value",
            plot_bgcolor="black",
            paper_bgcolor="black",
            font=dict(color="white"),
            legend=dict(
                bgcolor='rgba(0,0,0,0)',
                bordercolor='white',
                borderwidth=0
            )
        )
        
        fig.show()

    # PROPERTIES
    @property
    def step_idx(self):
        return self._step_idx + self.meta_lookback+1
        
    @property
    def phase(self):
        return self._phase

    @phase.setter
    def phase(self, value):
        raise AttributeError("phase is read-only after initialization")

