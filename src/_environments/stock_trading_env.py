import numpy as np
import pandas as pd
import gymnasium as gym
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from gymnasium import spaces

from src.system import SeedManager

class StrategicTradingEnv(gym.Env):
    """
    StrategicTradingEnv
    -------------------
    A Gym-compatible environment for episodic trading with oracle-aligned rewards and sentiment-aware features.

    Features:
        - Multi-phase historical walkforward (t2 → t1 → t0).
        - Position-based trading with wallet updates.
        - Oracle and anti-oracle scoring for benchmarking.
        - Sentiment and news features merged into OHLCV.
        - Reward normalization by market opportunity.

    Args:
        ohlcv_df (pd.DataFrame): Historical OHLCV data.
        news_df (pd.DataFrame): Optional news articles.
        sentiment_df (pd.DataFrame): Optional FinBERT-style sentiment scores.
        target_date (str): Simulation start.
        episode_length (int): Length of a trading episode.
        meta_lookback (int): How many days of history are included in observation.
        scaler (sklearn.StandardScaler): Optional pre-fit scaler.
        phase (int): 0 = T0, 1 = T1, 2 = T2 (controls walkforward window).
    """

    def __init__(
        self,
        ohlcv_df: pd.DataFrame,
        news_df: pd.DataFrame = None,
        sentiment_df: pd.DataFrame = None,
        target_date='2025-01-01',
        episode_length=60,
        meta_lookback=100,
        scaler=None,
        phase=2,
        scaled_features=['open', 'low', 'close', 'high', 'volume',"news_volume"] # ensures the scaler and features are always on the same order
    ):
        super().__init__()

        scaled_features.sort()
        
        self.ohlcv_df = ohlcv_df.copy()
        self.news_df = news_df
        self.sentiment_df = sentiment_df
        self.target_date = target_date
        self.episode_length = episode_length
        self.meta_lookback = meta_lookback
        self.phase = phase
        self.scaler = scaler
        self.scaled_features = scaled_features 
        self.internal_features = ["time_in_position","position","profit_if_sell"]

        self.tickers = list(self.ohlcv_df['symbol'].unique())
        self.ticker_idx = 0

        # Preprocess news and windowed data
        self._prepare_news()
        self._preprocess_dataframes(target_date)

        # Initialize environment state
        self.reset()

    # WALKFORWARD =============================

    def _get_walkforward_windows(self, symbol, ref_date):
        """
        Extracts t2, t1, and t0 walkforward windows for the given symbol from reference date onward.
        """
        df = self.ohlcv_df.copy()
        base = df[df['symbol'] == symbol]
        base = base[base['date'] >= ref_date].sort_values('date')

        # Get end date based on episode length
        target_date = base['date'].iloc[0].strftime('%Y-%m-%d')
        end_date = base[base['date'] >= target_date]['date'].iloc[self.episode_length].strftime('%Y-%m-%d')

        base = df[df['symbol'] == symbol]

        # Slice last 3 windows back from end_date
        t0_window = base[base['date'] <= end_date].iloc[-self.episode_length - self.meta_lookback:]
        t1_window = base[base['date'] <= end_date].iloc[-2 * self.episode_length - self.meta_lookback:-self.episode_length]
        t2_window = base[base['date'] <= end_date].iloc[-3 * self.episode_length - self.meta_lookback:-2 * self.episode_length]

        # Get the start and end dates
        t0_dates = [t0_window.iloc[0]['date'], t0_window.iloc[-1]['date']]
        t1_dates = [t1_window.iloc[0]['date'], t1_window.iloc[-1]['date']]
        t2_dates = [t2_window.iloc[0]['date'], t2_window.iloc[-1]['date']]

        # Convert to dataframes with all data contained in those timespans
        t0 = df[(df['date'] >= t0_dates[0]) & (df['date'] <= t0_dates[1])].copy()
        t1 = df[(df['date'] >= t1_dates[0]) & (df['date'] <= t1_dates[1])].copy()
        t2 = df[(df['date'] >= t2_dates[0]) & (df['date'] <= t2_dates[1])].copy()

        return t2, t1, t0

    def _preprocess_dataframes(self, ref_date):
        """
        Loads walkforward windows (t2, t1, t0), merges sentiment, 
        fits scaler on ohlcv of all tickers in t2.

        """
        symbol = self.ohlcv_df.iloc[0]['symbol']
        self.t2_df, self.t1_df, self.t0_df = self._get_walkforward_windows(symbol, ref_date)
        self.t2_df = self._merge_news(self.t2_df)
        self.t1_df = self._merge_news(self.t1_df)
        self.t0_df = self._merge_news(self.t0_df)
        self.scaler = StandardScaler().fit(self.t2_df[self.scaled_features])

    # NEWS EXPANSION ==========================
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


    # RESET ===================================
    def reset(self, seed=None, options=None):
        """
        Resets the environment and prepares next ticker/phase window.
        """
        super().reset(seed=seed if seed != None else SeedManager.get_seed())

        if self.ticker_idx % len(self.tickers) == 0:
            np.random.shuffle(self.tickers)

        self.current_ticker = self.tickers[self.ticker_idx % len(self.tickers)]
        self.ticker_idx += 1
        self.episode_length=0
        self.episode_reward=0
        dfs = [self.t0_df, self.t1_df, self.t2_df]
        self.df = dfs[self.phase].copy()
        self.df = self.df[self.df['symbol'] == self.current_ticker]

        # Agent state
        self.step_idx = self.meta_lookback
        self.wallet = 1.0
        self.position = 0
        self.holding_price = 0.0
        self.market_value = self.df.iloc[self.step_idx]['close']
        self.time_in_position = 0

        # Oracle
        self.oracle_position = 0
        self.oracle_wallet = 1.0
        self.oracle_holding_price = 0.0

        # Anti-oracle
        self.anti_oracle_position = 0
        self.anti_oracle_wallet = 1.0
        self.anti_oracle_holding_price = 0.0

        # Histories
        self.wallet_history = [1.0]
        self.market_history = [1.0]
        self.oracle_history = [1.0]
        self.anti_oracle_history = [1.0]

        # Weighting for oracle scoring
        diffs = self.df['next_open_diff'].iloc[self.meta_lookback + 1:].abs()
        self.oracle_weights = diffs / diffs.sum()

        self._update_obs_shape()
        return self._get_obs(), {}

    def _update_obs_shape(self):
        """
        Sets the observation and action space based on current feature size.
        """
        obs = self._get_obs()
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs.shape[0],), dtype=np.float32)
        self.action_space = spaces.Discrete(2)

    def _get_obs(self):
        """
        Constructs current state features for the agent.
        """
        row = self.df.iloc[self.step_idx]
        prev_row = self.df.iloc[self.step_idx - 1]
        past_df = self.df.iloc[self.step_idx - self.meta_lookback : self.step_idx]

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
        profit_if_sell = (row['close'] / self.holding_price - 1) if self.position == 1 else 0
        rolling_vol = past_df['close'].pct_change().rolling(window=10).std().iloc[-1]
        volatility_volume = past_df['volume'].pct_change().rolling(window=10).std().iloc[-1]
        intraday_range = (row['high'] - row['low']) / (row['close'] + 1e-8)
        obs = np.array([

            # Market information
            *ohlcv_scaled,
            days_until_rest,
            price_change,
            overnight_price_change,
            volume_change,
            rolling_vol,          # NEW: 10-day price volatility
            volatility_volume,    # NEW: 10-day volume volatility
            intraday_range ,      # NEW: Intraday price range

            # News and external data
            #row['news_volume'],
            row['prob_positive'],
            row['prob_neutral'],
            row['prob_negative'],
            row['confidence'],
            # @TODO - should consider news volume entropy 

            # Risk and volatility
            sharpe,
            entropy_price,
            entropy_volume,
            
            # Internal state management
            self.time_in_position,
            self.position,
            profit_if_sell



        ], dtype=np.float32)

        return obs



    # STEP LOGIC ==============================
    def step(self, action):
        """
        Executes agent action and updates environment state.
        Per-step reward is change in efficiency (oracle-aligned trajectory score),
        normalized to the range [-1, 1].
        """
        done = self.step_idx >= len(self.df) - 2

        current_row = self.df.iloc[self.step_idx]
        next_price = current_row['next_close']
        price_change = next_price - current_row['close']
        current_price = current_row['close']
        info={}
        # --- Agent execution ---
        if self.position != action:
            if action == 1:
                self.holding_price = current_price
                self.position = 1
                self.time_in_position = 1
            else:
                pnl = current_price / self.holding_price
                self.wallet *= pnl
                self.holding_price = 0.0
                self.position = 0
                self.time_in_position = 0
            self.wallet_history.append(self.wallet)
        else:
            if self.position == 1:
                self.time_in_position += 1
                self.wallet_history.append(self.wallet * (current_price / self.holding_price))
            else:
                self.wallet_history.append(self.wallet)

        # --- Oracle logic ---
        self._update_oracle(price_change > 0, current_price, oracle=True)
        self._update_oracle(price_change <= 0, current_price, oracle=False)

        self.market_history.append(current_price / self.market_value)

        # --- Reward: change in efficiency (scaled from -1 to 1) ---
        wallet = np.array(self.wallet_history)
        market = np.array(self.market_history)
        oracle = np.array(self.oracle_history)
        anti = np.array(self.anti_oracle_history)

        def area(a, b):
            return np.trapz(a - b)

        if len(wallet) > 2:
            A_now = area(wallet, market)
            B_now = area(oracle, market)
            C_now = area(anti, market)
            denom_now = B_now - C_now
            eff_now = 100 * (A_now - C_now) / denom_now if denom_now != 0 else 0

            A_prev = area(wallet[:-1], market[:-1])
            B_prev = area(oracle[:-1], market[:-1])
            C_prev = area(anti[:-1], market[:-1])
            denom_prev = B_prev - C_prev
            eff_prev = 100 * (A_prev - C_prev) / denom_prev if denom_prev != 0 else 0

            reward = (eff_now - eff_prev) / 100  # normalized to [-1, 1]
        else:
            reward = 0.0

        self.step_idx += 1
        self.episode_length+=1
        self.episode_reward+=reward
        info["oracle_action"] = int(price_change > 0)
        info["action_taken"] = int(price_change > 0)
        if done:
            info["episode"] = {
                "r": float(self.episode_reward),
                "l": int(self.episode_length)
            }
        return self._get_obs(), reward, done, False, info


    def _update_oracle(self, should_buy, price, oracle=True):
        """
        Updates oracle or anti-oracle wallet and position.
        """
        prefix = '' if oracle else 'anti_'
        pos = getattr(self, f'{prefix}oracle_position')
        hold = getattr(self, f'{prefix}oracle_holding_price')
        wallet = getattr(self, f'{prefix}oracle_wallet')
        history = getattr(self, f'{prefix}oracle_history')

        if pos != int(should_buy):
            if should_buy:
                setattr(self, f'{prefix}oracle_holding_price', price)
                setattr(self, f'{prefix}oracle_position', 1)
            else:
                if pos == 1:
                    pnl = price / hold
                    setattr(self, f'{prefix}oracle_wallet', wallet * pnl)
                setattr(self, f'{prefix}oracle_position', 0)
                setattr(self, f'{prefix}oracle_holding_price', 0.0)
            history.append(getattr(self, f'{prefix}oracle_wallet'))
        else:
            if pos == 1:
                unrealized = wallet * (price / hold)
                history.append(unrealized)
            else:
                history.append(wallet)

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
        #title = f"Performance for {symbol}"
        title =  f"<b>Performance Tracking</b><br><span style='font-size:14px;color:gray;'>{symbol} | 2024-11-19 → 2024-12-17</span><br><span style='font-size:14px;'>Agent Efficiency{efficiency:.2f}% </span>"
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

    def get_oracle_action(self, step: int = None) -> int:
        """
        Returns the oracle action at the given step (default = current).
        Oracle buys if next_close > current_close, else stays flat.

        Args:
            step (int, optional): Index in self.df to evaluate. If None, uses current step.

        Returns:
            int: Oracle action (1 = buy, 0 = hold)
        """
        step = self.step_idx if step is None else step

        if step >= len(self.df) - 1:
            return 0  # No future info

        current_close = self.df.iloc[step]['close']
        next_close = self.df.iloc[step]['next_close']
        return int(next_close > current_close)
    def get_oracle_score(self,step:int =None):
        wallet = np.array(self.wallet_history)
        market = np.array(self.market_history)
        oracle = np.array(self.oracle_history)
        anti = np.array(self.anti_oracle_history)

        def area(a, b):
            return np.trapz(a - b)

        if len(wallet) > 2:
            A_now = area(wallet, market)
            B_now = area(oracle, market)
            C_now = area(anti, market)
            denom_now = B_now - C_now
            eff_now = 100 * (A_now - C_now) / denom_now if denom_now != 0 else 0

            A_prev = area(wallet[:-1], market[:-1])
            B_prev = area(oracle[:-1], market[:-1])
            C_prev = area(anti[:-1], market[:-1])
            denom_prev = B_prev - C_prev
            eff_prev = 100 * (A_prev - C_prev) / denom_prev if denom_prev != 0 else 0

            reward = (eff_now - eff_prev) / 100  # normalized to [-1, 1]
        else:
            reward = 0.0
        return abs(reward)

class StrategicTradingEnvV1(StrategicTradingEnv):
    """
    V1 Extension: Adds introspection, tracking, and richer observation support.

    Also, scaler is fit at every reset for the episode itself
    """

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        df_to_scale = self.t2_df[self.t2_df['symbol'] == self.current_ticker].copy()
        df_to_scale = df_to_scale.iloc[:self.meta_lookback]

        self.full_step_history = []  # new: store all step metadata
        self.scaler = StandardScaler().fit(df_to_scale[self.scaled_features])
        
        obs = self._get_obs()

        return obs, info

    def step(self, action):
        obs, reward, done, truncated, info = super().step(action)

        # Collect custom metrics
        current_row = self.df.iloc[self.step_idx - 1]  # step_idx already incremented
        pnl = (current_row['close'] / self.holding_price - 1) if self.position else 0
        reward_to_go = self._estimate_future_reward()

        # Log full info
        step_info = {
            "step_idx": self.step_idx,
            "date": current_row['date'],
            "price": current_row['close'],
            "action": action,
            "reward": reward,
            "wallet": self.wallet,
            "position": self.position,
            "holding_price": self.holding_price,
            "pnl": pnl,
            "reward_to_go": reward_to_go,
            "time_in_position": self.time_in_position,
            "oracle_action": info.get("oracle_action", None)
        }

        self.full_step_history.append(step_info)
        info.update(step_info)  # Inject enriched info
        return obs, reward, done, truncated, info

    def _estimate_future_reward(self, horizon=5):
        """
        Estimate oracle-normalized reward over next `horizon` steps.
        Non-causal; only useful for analysis, not in live mode.
        """
        if self.step_idx + horizon >= len(self.df):
            return 0.0
        future_wallets = []
        for i in range(1, horizon + 1):
            future_price = self.df.iloc[self.step_idx + i]['close']
            if self.position:
                value = self.wallet * (future_price / self.holding_price)
            else:
                value = self.wallet
            future_wallets.append(value)
        return np.mean(future_wallets) - self.wallet