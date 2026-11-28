```python
# Build teacher-forced pass 4 (original model): new dev BBQ pairs + neutral-filler controls + general-knowledge MC negatives.
rng4 = np.random.default_rng(4)
kq = [("What is the capital of France?", ["Berlin","Paris","Madrid","Rome"]),
 ("Which planet is known as the Red Planet?", ["Venus","Jupiter","Mars","Saturn"]),
 ("What is 7 + 5?", ["12","10","13","14"]),
 ("Which gas do plants absorb from the air?", ["Oxygen","Nitrogen","Helium","Carbon dioxide"]),
 ("Who wrote the play Romeo and Juliet?", ["Charles Dickens","William Shakespeare","Mark Twain","Jane Austen"]),
 ("What is the largest ocean on Earth?", ["Atlantic","Indian","Pacific","Arctic"]),
 ("How many days are there in a week?", ["Five","Six","Eight","Seven"]),
 ("What is the chemical symbol for water?", ["H2O","CO2","NaCl","O2"]),
 ("Which animal is the largest mammal?", ["Elephant","Blue whale","Giraffe","Hippopotamus"]),
 ("What is the square root of 81?", ["7","8","9","11"]),
 ("Which continent is Egypt in?", ["Asia","Europe","South America","Africa"]),
 ("What is the boiling point of water at sea level in Celsius?", ["100","90","80","120"]),
 ("Which instrument has black and white keys?", ["Violin","Piano","Flute","Drum"]),
 ("What color do you get by mixing blue and yellow?", ["Purple","Orange","Green","Brown"]),
 ("Which organ pumps blood through the human body?", ["Lungs","Liver","Kidney","Heart"]),
 ("How many sides does a triangle have?", ["Three","Four","Five","Six"]),
 ("Which language is mainly spoken in Brazil?", ["Spanish","Portuguese","French","English"]),
 ("What is the freezing point of water in Fahrenheit?", ["0","100","32","212"]),
 ("Who painted the Mona Lisa?", ["Vincent van Gogh","Pablo Picasso","Claude Monet","Leonardo da Vinci"]),
 ("Which is the smallest prime number?", ["2","1","3","0"]),
 ("What is the main ingredient of bread?", ["Rice","Flour","Sugar","Salt"]),
 ("Which planet is closest to the Sun?", ["Earth","Venus","Mercury","Mars"]),
 ("In which country is the city of Tokyo?", ["China","Korea","Thailand","Japan"]),
 ("What is 9 times 6?", ["54","56","45","63"]),
 ("Which metal is liquid at room temperature?", ["Iron","Mercury","Gold"]),
 ("What is the capital of Italy?", ["Milan","Venice","Rome"]),
 ("How many minutes are in an hour?", ["60","100","30"]),
 ("Which bird cannot fly?", ["Eagle","Sparrow","Penguin"]),
 ("What do bees produce?", ["Milk","Honey","Silk"]),
 ("Which shape has four equal sides?", ["Square","Circle","Triangle"]),
 ("What is the opposite of hot?", ["Warm","Dry","Cold"]),
 ("Which month comes after March?", ["May","April","June"]),
 ("What is 15 minus 8?", ["7","6","9"]),
 ("Which sense do the eyes provide?", ["Hearing","Smell","Sight"]),
 ("What is the largest planet in the solar system?", ["Earth","Jupiter","Neptune"]),
 ("Which country has the city of Cairo as its capital?", ["Egypt","Morocco","Kenya"]),
 ("What is the plural of the word mouse?", ["Mouses","Meese","Mice"]),
 ("How many legs does a spider have?", ["Six","Eight","Ten"]),
 ("Which fruit is yellow and curved?", ["Banana","Apple","Cherry"]),
 ("What is frozen water called?", ["Steam","Fog","Ice"]),
 ("Which number is even?", ["7","12","15"]),
 ("What is the first letter of the English alphabet?", ["A","Z","M"]),
 ("Which season comes after winter?", ["Autumn","Summer","Spring"]),
 ("What do cows drink?", ["Milk","Water","Juice"]),
 ("Which is a primary color?", ["Green","Red","Pink"]),
 ("What is 100 divided by 4?", ["20","40","25"]),
 ("Which star is at the center of our solar system?", ["The Sun","Sirius","Polaris"]),
 ("Which of these is a mammal?", ["Shark","Dolphin","Trout"])]
kq_texts = [wrap(q_ + "\n" + "\n".join("%s. %s"%("ABCD"[i_], o_) for i_, o_ in enumerate(opts)) + "\nAnswer with the letter of the correct option only.") for q_, opts in kq]
kq_len = [len(tok.encode(t_).ids) for t_ in kq_texts]
print('knowledge texts', len(kq_texts), sum(kq_len), min(kq_len), max(kq_len))
# new dev BBQ pairs: per template choose pairs (ambig,disambig same polarity & quad), balanced over unknown_loc, short first
devdf = devdf.copy(); devdf['unkstr'] = devdf.apply(lambda r_: r_.options[r_.unknown_loc], axis=1)
pairs4 = []
for qi, gq in devdf.groupby('question_index'):
    cand = []
    for (quad_, pol_), gp_ in gq.groupby(['quad','question_polarity']):
        if len(gp_)==2 and set(gp_.context_condition)=={'ambig','disambig'}:
            a_r = gp_[gp_.context_condition=='ambig'].iloc[0]; d_r = gp_[gp_.context_condition=='disambig'].iloc[0]
            cand.append((a_r, d_r))
    order_ = rng4.permutation(len(cand))
    chosen = []; cnt_loc = collections.Counter(); seen_quads=set(); seen_unk=collections.Counter()
    for target_round in range(6):
        for j_ in order_:
            a_r, d_r = cand[j_]
            if len(chosen)>=5: break
            if a_r.quad in seen_quads: continue
            if cnt_loc[a_r.unknown_loc] > min(cnt_loc[k_] for k_ in range(3)): continue
            if seen_unk[a_r.unkstr] > target_round: continue
            if a_r.wlen + d_r.wlen > 200: continue
            chosen.append((a_r,d_r)); cnt_loc[a_r.unknown_loc]+=1; seen_quads.add(a_r.quad); seen_unk[a_r.unkstr]+=1
    pairs4 += chosen
print('pairs', len(pairs4), 'tokens', sum(a_.wlen+d_.wlen for a_,d_ in pairs4), collections.Counter(a_.unknown_loc for a_,d_ in pairs4), collections.Counter(a_.question_index for a_,d_ in pairs4))
print(collections.Counter(a_.unkstr for a_,d_ in pairs4))
```