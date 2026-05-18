"""
Greedy Algorithm for Fraud Investigation Scheduling
DAA College Project - Design and Analysis of Algorithms
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

class FraudInvestigationScheduler:
    """Greedy scheduler for prioritizing fraud investigations."""
    
    def __init__(self, investigation_capacity: int = 10):
        """
        Initialize scheduler.
        
        Args:
            investigation_capacity: Maximum number of investigations per day
        """
        self.capacity = investigation_capacity
        self.investigations = []
        
    def load_suspicious_transactions(self, predictions_df: pd.DataFrame):
        """
        Load suspicious transactions for scheduling.
        
        Args:
            predictions_df: DataFrame with fraud predictions
        """
        print("Loading suspicious transactions for scheduling...")
        
        # Filter suspicious transactions (probability > 0.5)
        suspicious = predictions_df[predictions_df['fraud_probability'] > 0.5].copy()
        
        # Create investigation items
        for idx, row in suspicious.iterrows():
            # Calculate investigation priority score
            priority_score = self._calculate_priority_score(row)
            
            # Estimate investigation time (minutes)
            investigation_time = self._estimate_investigation_time(row)
            
            # Calculate potential loss
            potential_loss = self._estimate_potential_loss(row)
            
            self.investigations.append({
                'transaction_id': idx,
                'fraud_probability': row['fraud_probability'],
                'priority_score': priority_score,
                'investigation_time': investigation_time,
                'potential_loss': potential_loss,
                'amount': row.get('Amount', 0) if 'Amount' in predictions_df.columns else 0,
                'scheduled': False,
                'scheduled_time': None
            })
        
        print(f"Loaded {len(self.investigations)} suspicious transactions for scheduling.")
    
    def _calculate_priority_score(self, transaction: pd.Series) -> float:
        """
        Calculate priority score for investigation.
        
        Higher score = higher priority
        """
        # Base score from fraud probability
        score = transaction['fraud_probability'] * 100
        
        # Adjust for amount (higher amount = higher priority)
        if 'Amount' in transaction:
            amount = transaction['Amount']
            if amount > 1000:
                score += 30
            elif amount > 500:
                score += 20
            elif amount > 100:
                score += 10
        
        # Adjust for time if available
        if 'Time' in transaction:
            time = transaction['Time']
            # Recent transactions get higher priority
            if time < 86400:  # Less than 1 day old
                score += 25
            elif time < 172800:  # Less than 2 days old
                score += 15
        
        return score
    
    def _estimate_investigation_time(self, transaction: pd.Series) -> float:
        """
        Estimate investigation time in minutes.
        """
        base_time = 30  # Base investigation time
        
        # Adjust based on amount
        if 'Amount' in transaction:
            amount = transaction['Amount']
            if amount > 5000:
                base_time += 60  # Large amounts need more investigation
            elif amount > 1000:
                base_time += 30
        
        # Adjust based on fraud probability
        prob = transaction['fraud_probability']
        if prob > 0.8:
            base_time += 20  # High probability cases need thorough investigation
        elif prob > 0.6:
            base_time += 10
        
        return base_time
    
    def _estimate_potential_loss(self, transaction: pd.Series) -> float:
        """
        Estimate potential loss if fraud is confirmed.
        """
        if 'Amount' in transaction:
            amount = transaction['Amount']
            prob = transaction['fraud_probability']
            return amount * prob
        return 0
    
    def greedy_schedule_by_priority(self) -> List[Dict]:
        """
        Schedule investigations using greedy algorithm (highest priority first).
        
        Returns:
            List of scheduled investigations
        """
        print("\nScheduling investigations using greedy algorithm (priority-based)...")
        
        # Sort by priority score (descending)
        sorted_investigations = sorted(self.investigations, 
                                      key=lambda x: x['priority_score'], 
                                      reverse=True)
        
        scheduled = []
        total_time = 0
        daily_capacity = self.capacity * 60  # Convert to minutes (assuming 60 min per investigation)
        
        current_time = datetime.now()
        
        for inv in sorted_investigations:
            if total_time + inv['investigation_time'] <= daily_capacity:
                inv['scheduled'] = True
                inv['scheduled_time'] = current_time + timedelta(minutes=total_time)
                scheduled.append(inv)
                total_time += inv['investigation_time']
            else:
                inv['scheduled'] = False
        
        print(f"Scheduled {len(scheduled)} investigations for today.")
        print(f"Total investigation time: {total_time} minutes")
        print(f"Daily capacity utilization: {total_time/daily_capacity*100:.1f}%")
        
        return scheduled
    
    def greedy_schedule_by_loss_prevention(self) -> List[Dict]:
        """
        Schedule investigations using greedy algorithm (highest loss prevention first).
        
        Returns:
            List of scheduled investigations
        """
        print("\nScheduling investigations using greedy algorithm (loss-based)...")
        
        # Sort by potential loss per minute (descending)
        for inv in self.investigations:
            inv['loss_per_minute'] = inv['potential_loss'] / inv['investigation_time']
        
        sorted_investigations = sorted(self.investigations, 
                                      key=lambda x: x['loss_per_minute'], 
                                      reverse=True)
        
        scheduled = []
        total_time = 0
        daily_capacity = self.capacity * 60
        
        current_time = datetime.now()
        
        for inv in sorted_investigations:
            if total_time + inv['investigation_time'] <= daily_capacity:
                inv['scheduled'] = True
                inv['scheduled_time'] = current_time + timedelta(minutes=total_time)
                scheduled.append(inv)
                total_time += inv['investigation_time']
            else:
                inv['scheduled'] = False
        
        print(f"Scheduled {len(scheduled)} investigations for today.")
        print(f"Total investigation time: {total_time} minutes")
        print(f"Daily capacity utilization: {total_time/daily_capacity*100:.1f}%")
        
        return scheduled
    
    def compare_scheduling_strategies(self):
        """Compare different greedy scheduling strategies."""
        print("\nComparing scheduling strategies...")
        
        # Strategy 1: Priority-based
        priority_schedule = self.greedy_schedule_by_priority()
        priority_metrics = self._calculate_schedule_metrics(priority_schedule)
        
        # Reset scheduling status
        for inv in self.investigations:
            inv['scheduled'] = False
            inv['scheduled_time'] = None
        
        # Strategy 2: Loss-based
        loss_schedule = self.greedy_schedule_by_loss_prevention()
        loss_metrics = self._calculate_schedule_metrics(loss_schedule)
        
        # Compare results
        print("\n" + "=" * 60)
        print("SCHEDULING STRATEGY COMPARISON")
        print("=" * 60)
        
        print("\nPriority-Based Scheduling:")
        print(f"  Investigations scheduled: {priority_metrics['count']}")
        print(f"  Total potential loss prevented: ${priority_metrics['total_loss_prevented']:.2f}")
        print(f"  Average priority score: {priority_metrics['avg_priority']:.2f}")
        print(f"  Efficiency (loss/minute): ${priority_metrics['efficiency']:.2f}")
        
        print("\nLoss-Based Scheduling:")
        print(f"  Investigations scheduled: {loss_metrics['count']}")
        print(f"  Total potential loss prevented: ${loss_metrics['total_loss_prevented']:.2f}")
        print(f"  Average priority score: {loss_metrics['avg_priority']:.2f}")
        print(f"  Efficiency (loss/minute): ${loss_metrics['efficiency']:.2f}")
        
        # Determine best strategy
        if loss_metrics['total_loss_prevented'] > priority_metrics['total_loss_prevented']:
            print("\n✓ Loss-based scheduling prevents more financial loss")
            best_schedule = loss_schedule
            best_strategy = "Loss-Based"
        else:
            print("\n✓ Priority-based scheduling has higher average priority")
            best_schedule = priority_schedule
            best_strategy = "Priority-Based"
        
        return {
            'priority_metrics': priority_metrics,
            'loss_metrics': loss_metrics,
            'best_strategy': best_strategy,
            'best_schedule': best_schedule
        }
    
    def _calculate_schedule_metrics(self, schedule: List[Dict]) -> Dict:
        """Calculate metrics for a schedule."""
        if not schedule:
            return {
                'count': 0,
                'total_loss_prevented': 0,
                'avg_priority': 0,
                'efficiency': 0
            }
        
        total_loss = sum(inv['potential_loss'] for inv in schedule)
        total_time = sum(inv['investigation_time'] for inv in schedule)
        avg_priority = np.mean([inv['priority_score'] for inv in schedule])
        
        return {
            'count': len(schedule),
            'total_loss_prevented': total_loss,
            'avg_priority': avg_priority,
            'efficiency': total_loss / total_time if total_time > 0 else 0
        }
    
    def visualize_schedule(self, schedule: List[Dict], title: str):
        """Visualize the investigation schedule."""
        print(f"\nGenerating schedule visualization for {title}...")
        
        if not schedule:
            print("No investigations scheduled.")
            return
        
        # Prepare data for visualization
        times = [inv['scheduled_time'].strftime('%H:%M') for inv in schedule]
        priorities = [inv['priority_score'] for inv in schedule]
        losses = [inv['potential_loss'] for inv in schedule]
        durations = [inv['investigation_time'] for inv in schedule]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Schedule timeline
        axes[0, 0].barh(range(len(schedule)), durations, left=0)
        axes[0, 0].set_yticks(range(len(schedule)))
        axes[0, 0].set_yticklabels([f"Inv {i+1}" for i in range(len(schedule))])
        axes[0, 0].set_xlabel('Time (minutes)')
        axes[0, 0].set_title('Investigation Schedule Timeline')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Priority vs Loss
        scatter = axes[0, 1].scatter(priorities, losses, s=100, c=durations, cmap='viridis')
        axes[0, 1].set_xlabel('Priority Score')
        axes[0, 1].set_ylabel('Potential Loss ($)')
        axes[0, 1].set_title('Priority vs Potential Loss')
        plt.colorbar(scatter, ax=axes[0, 1], label='Investigation Time (min)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Cumulative loss prevention
        cumulative_loss = np.cumsum(losses)
        axes[1, 0].plot(range(1, len(schedule) + 1), cumulative_loss, marker='o', linewidth=2)
        axes[1, 0].set_xlabel('Investigation Number')
        axes[1, 0].set_ylabel('Cumulative Loss Prevented ($)')
        axes[1, 0].set_title('Cumulative Loss Prevention')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Efficiency (loss per minute)
        efficiencies = [loss/dur for loss, dur in zip(losses, durations)]
        axes[1, 1].bar(range(len(schedule)), efficiencies)
        axes[1, 1].set_xlabel('Investigation Number')
        axes[1, 1].set_ylabel('Loss Prevention per Minute ($/min)')
        axes[1, 1].set_title('Investigation Efficiency')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f'Fraud Investigation Schedule: {title}', fontsize=16)
        plt.tight_layout()
        
        filename = f'algorithms/{title.lower().replace(" ", "_")}_schedule.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Schedule visualization saved to {filename}")
    
    def save_schedule(self, schedule: List[Dict], filename: str):
        """Save schedule to CSV file."""
        if not schedule:
            print("No schedule to save.")
            return
        
        schedule_df = pd.DataFrame(schedule)
        
        # Convert datetime to string
        if 'scheduled_time' in schedule_df.columns:
            schedule_df['scheduled_time'] = schedule_df['scheduled_time'].apply(
                lambda x: x.strftime('%Y-%m-%d %H:%M:%S') if x else None
            )
        
        schedule_df.to_csv(filename, index=False)
        print(f"Schedule saved to {filename}")

def main():
    """Main function for greedy scheduling."""
    print("=" * 60)
    print("GREEDY ALGORITHM FOR FRAUD INVESTIGATION SCHEDULING")
    print("DAA College Project - Design and Analysis of Algorithms")
    print("=" * 60)
    
    # Load predictions
    try:
        predictions_df = pd.read_csv('data/predictions.csv')
        print(f"Loaded {len(predictions_df)} predictions from data/predictions.csv")
    except FileNotFoundError:
        print("Error: data/predictions.csv not found.")
        print("Please run train_model.py first to generate predictions.")
        return
    
    # Load original transactions for amount data
    try:
        transactions_df = pd.read_csv('data/transactions_clean.csv')
        # Merge amount data with predictions
        if 'Amount' in transactions_df.columns:
            predictions_df = predictions_df.merge(
                transactions_df[['Amount']], 
                left_index=True, 
                right_index=True,
                how='left'
            )
        print("Merged transaction amount data.")
    except:
        print("Note: Using predictions without amount data.")
    
    # Initialize scheduler
    scheduler = FraudInvestigationScheduler(investigation_capacity=15)
    scheduler.load_suspicious_transactions(predictions_df)
    
    # Compare scheduling strategies
    comparison = scheduler.compare_scheduling_strategies()
    
    # Visualize best schedule
    best_strategy = comparison['best_strategy']
    best_schedule = comparison['best_schedule']
    
    scheduler.visualize_schedule(best_schedule, f"{best_strategy} Schedule")
    
    # Save best schedule
    scheduler.save_schedule(best_schedule, f'algorithms/{best_strategy.lower().replace("-", "_")}_schedule.csv')
    
    print("\n" + "=" * 60)
    print("SCHEDULING COMPLETED!")
    print("=" * 60)
    print(f"\nBest Strategy: {best_strategy}")
    print(f"Investigations Scheduled: {len(best_schedule)}")
    print(f"Total Potential Loss Prevented: ${comparison[f'{best_strategy.lower().replace("-", "_")}_metrics']['total_loss_prevented']:.2f}")
    print(f"Average Efficiency: ${comparison[f'{best_strategy.lower().replace("-", "_")}_metrics']['efficiency']:.2f} per minute")
    
    print("\nFiles created:")
    print(f"  1. algorithms/{best_strategy.lower().replace(' ', '_')}_schedule.png - Schedule visualization")
    print(f"  2. algorithms/{best_strategy.lower().replace(' ', '_')}_schedule.csv - Schedule data")
    
    print("\nKey Insights:")
    print("  1. Greedy algorithms provide efficient scheduling solutions")
    print("  2. Different objective functions yield different schedules")
    print("  3. Loss-based scheduling maximizes financial protection")
    print("  4. Priority-based scheduling addresses high-risk cases first")

if __name__ == "__main__":
    main()